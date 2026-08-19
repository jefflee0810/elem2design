"""Run one judge prompt over cases from a finished run, and render whatever it decides.

    # baseline prompt, local Qwen, 20 cases
    python JUDGE_DEBUG/judge_debug.py --prompt 01_choose.txt --limit 20

    # the same cases through GPT, so the two are directly comparable
    python JUDGE_DEBUG/judge_debug.py --prompt 03_choose_and_fix.txt --backend openai \
        --model gpt-5 --limit 20

Results go to `--out`, one directory per case, holding the exact prompt sent, the raw reply, the
parsed decision, and -- when the judge edited something -- a render of the edited turn next to the
render of the candidate it started from. Comparing two prompts is then a diff of two summary files.

The prompt is a `$name` template. Available slots:

    $canvas_width $canvas_height   canvas size in px
    $current_group                 the planner's turn_plan, pretty-printed JSON
    $target_group_elements         `element 16: kind=text, text="..."` per element in the group
    $candidate_block               `[CANDIDATE k]` + an <image> slot for each candidate
    $candidate_elements            each candidate's raw element JSON, labelled
    $n_candidates $max_candidate    N and N-1
    $accepted_elements             what the original run committed for this turn
    $previous_canvas_block         `[CANVAS BEFORE THIS TURN]` + an <image>, empty on turn 0

Every `<image>` in the rendered prompt is replaced, in order, by the pictures the slots refer to.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import re
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import renderer_env  # noqa: E402,F401  -- pin flags before opencole is imported

import actions  # noqa: E402
import backends
import zorder  # noqa: E402
import cases as cases_mod  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPT_DIR = os.path.join(HERE, "prompts")
# A group-order run: the lab's retry uses a group-order predictor, so the cases it replays have to
# be predicted under the same meaning of `order` -- otherwise the replayed turns and the resampled
# one disagree about what the number means. (`_CKPT1420_partial` is the first 75 designs of the
# temp-1.0 setting, kept when the ablation was restarted on checkpoint-2556.)
DEFAULT_RUN = ("/data/jaeho/jaeho/RESULTS/PIPELINE_TEST/"
               "qwen3_vl_pixle_intra_group_H_fix_wrap_retrieve_1st_temp_1.0_CKPT1420_partial")
MARKER = re.compile(r"<image:([^>]+)>")


def load_prompt(name: str) -> str:
    path = name if os.path.isabs(name) or os.path.exists(name) else os.path.join(PROMPT_DIR, name)
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def render_template(template: str, values: dict) -> str:
    """`$name` substitution, longest name first so `$canvas_width` beats `$canvas`."""
    out = template
    for k in sorted(values, key=len, reverse=True):
        out = out.replace(f"${k}", str(values[k]))
    return out


def build_prompt(case, template: str, *, with_previous: bool = True,
                 global_order: bool | None = None) -> tuple[str, list[str]]:
    """(prompt text, image paths in the order the text asks for them).

    Pictures can be requested two ways and both end up bound by NAME, never by position:

      * `$candidate_block` / `$previous_canvas_block` / `$group_assets_block` emit a keyed marker
        (`<image:cand:2>`) that is resolved from a registry.
      * A template can instead write a bare `<image>` under its own heading, which is resolved from
        the heading above it -- `[CANDIDATE 3]` takes cand_3.png, `[CANVAS BEFORE THIS TURN]` takes
        the previous canvas. Writing the labels out is what makes a long hand-built prompt readable,
        so it is supported, but a `<image>` with no such heading is still refused: filling it
        positionally is exactly what silently shifted every picture in the pipeline's own judge.

    A template may also name more candidates than a case has (06 spells out five). Blocks for
    candidates that do not exist are removed rather than left with a slot and no picture.
    """
    registry: dict[str, str] = {}

    # The predictor numbers `order` within a group, restarting at 0 each turn, which tells the
    # judge nothing about what is above what across the design -- and "hidden by another element"
    # is precisely what it is asked to diagnose. So every element JSON in the prompt is renumbered
    # to design-global z. Runs that already predict global order are left alone.
    if global_order is None:
        global_order = zorder.is_group_run(case.run)

    def as_shown(text, band):
        return zorder.globalise(case, text, band=band) if global_order else text

    prev_block = ""
    if with_previous and case.previous_canvas:
        registry["prev"] = case.previous_canvas
        prev_block = "[CANVAS BEFORE THIS TURN]\n<image:prev>\n"

    blocks = []
    for c in case.candidates:
        registry[f"cand:{c.k}"] = c.png
        blocks.append(f"[CANDIDATE {c.k}]\n<image:cand:{c.k}>\n")

    # The artwork behind each image element. `$target_group_elements` opens a slot per image
    # element (`asset=<image:asset:N>`), the same pictures the predictor is shown, so the judge can
    # tell "this element is missing" from "this element is placed but tiny". `$group_assets_block`
    # is the same set presented as its own labelled block, for prompts that want it called out.
    # Every element the prompt might list gets its artwork registered -- this group's AND the ones
    # already on the canvas, since a prompt that shows what was placed before should show what
    # those elements actually are. Registering is cheap; only the slots a template opens are sent.
    assets = case.group_assets()
    for i, path in case.assets_for(case.previous_element_ids() + case.target_ids):
        registry[f"asset:{i}"] = path
    assets_block = ""
    if assets and "$group_assets_block" in template:
        assets_block = (
            "[WHAT THE IMAGE ELEMENTS OF THIS GROUP ACTUALLY ARE]\n"
            "The source artwork for each image element, before placement.\n\n"
            + "\n".join(f"[ELEMENT {i} ASSET]\n<image:asset:{i}>\n" for i, _ in assets))

    text = template
    # turn 0 has nothing before it, so a hardcoded `[CANVAS BEFORE THIS TURN]` heading would open
    # a slot with no picture. Remove the heading and its slot together.
    if not prev_block:
        text = re.sub(r"\n*\[CANVAS BEFORE THIS TURN\]\s*\n\s*<image>\s*", "\n\n", text)
    # drop the blocks of candidates this case does not have, headings and slots together
    for k in range(len(case.candidates), 16):
        text = re.sub(rf"\n*\[CANDIDATE {k}\][^\[]*", "\n", text)
        text = re.sub(rf"\n*\[PREDICTION[^\]]*CANDIDATE {k}\][^\[]*", "\n", text)
        text = text.replace(f"$candidate_{k}_prediction", "")

    values = {
        "canvas_width": case.canvas[0],
        "canvas_height": case.canvas[1],
        # both spellings: $current_group is the original, $current_group_json reads better
        "current_group": json.dumps(case.plan, ensure_ascii=False, indent=2),
        "current_group_json": json.dumps(case.plan, ensure_ascii=False, indent=2),
        # both slots name the same list; the inventory carries asset slots unless the separate
        # assets block is in play, and _element_lines never does
        "target_group_elements": case.target_lines(asset_marker=not assets_block),
        "current_group_element_lines": case.element_lines(case.target_ids),
        "previous_element_lines": (case.element_lines(case.previous_element_ids())
                                   or "(nothing placed yet)"),
        "previous_predictions": (as_shown(case.previous_accepted(), "previous")
                                 or "(nothing placed yet)"),
        "candidate_block": "\n".join(blocks),
        "candidate_elements": "\n\n".join(
            f"[CANDIDATE {c.k} ELEMENTS]\n{as_shown(c.text.strip(), 'current')}"
            for c in case.candidates),
        "accepted_elements": as_shown(case.accepted_text.strip(), "current"),
        "group_assets_block": assets_block,
        "previous_canvas_block": prev_block,
        "n_candidates": len(case.candidates),
        "max_candidate": len(case.candidates) - 1,
    }
    for c in case.candidates:
        values[f"candidate_{c.k}_prediction"] = as_shown(c.text.strip(), "current")

    text = render_template(text, values)

    # a template that never mentions $previous_canvas_block still gets the picture, first
    if prev_block and "<image:prev>" not in text and "[CANVAS BEFORE THIS TURN]" not in text:
        text = prev_block + "\n" + text

    # bind a bare `<image>` to the heading above it
    def bind(m):
        before = text[: m.start()]
        head = None
        for pat, key in ((r"\[CANDIDATE (\d+)\][^\[]*$", "cand"),
                         (r"\[CANVAS BEFORE THIS TURN\][^\[]*$", "prev"),
                         (r"\[ELEMENT (\d+) ASSET\][^\[]*$", "asset")):
            mm = re.search(pat, before, re.DOTALL)
            if mm:
                head = f"{key}:{mm.group(1)}" if mm.groups() else key
                break
        if head is None or head not in registry:
            raise ValueError(
                f"{case.label}: a bare '<image>' at char {m.start()} has no usable heading above "
                f"it (looked for [CANDIDATE k] / [CANVAS BEFORE THIS TURN] / [ELEMENT k ASSET]"
                f"{f'; resolved to {head!r} which is not available' if head else ''}). "
                f"Use $candidate_block / $previous_canvas_block / $group_assets_block, or put the "
                f"picture under its own heading."
            )
        return f"<image:{head}>"

    text = re.sub(r"<image>", bind, text)

    images, out, pos = [], [], 0
    for m in MARKER.finditer(text):
        key = m.group(1)
        if key not in registry:
            raise ValueError(f"{case.label}: unknown image marker {m.group(0)}")
        images.append(registry[key])
        out.append(text[pos:m.start()])
        out.append("<image>")
        pos = m.end()
    out.append(text[pos:])
    return "".join(out), images


def run_case(case, template, backend, out_dir, *, order_mode=None, do_render=True,
             retry_runner=None, retry_n=5, retry_temperature=1.0) -> dict:
    text, images = build_prompt(case, template)
    parts = backends.build_parts(text, images)
    raw, info = backend.complete(parts)
    decision = actions.parse_response(raw, len(case.candidates))

    cdir = os.path.join(out_dir, case.dirname, case.turn)
    os.makedirs(cdir, exist_ok=True)
    with open(os.path.join(cdir, "prompt.txt"), "w", encoding="utf-8") as fh:
        fh.write(text)
    with open(os.path.join(cdir, "raw.txt"), "w", encoding="utf-8") as fh:
        fh.write(raw)

    chosen = decision["choice"]
    base_text = case.candidates[chosen].text

    # `order` arrives in the judge's numbering (design-global) and every other field in the
    # element's own, so they are applied separately: fields merge in place, z is a renumbering of
    # the whole design.
    field_edits, moves = actions.split_order_edits(decision["edits"])
    edited_text, applied = (base_text, [])
    if field_edits:
        edited_text, applied = actions.apply_edits(base_text, field_edits)

    prev_chunks = actions.previous_chunks(case)
    bands = zorder.bands_for(case, edited_text)
    zresult = zorder.apply(bands, moves) if moves else None
    gmap = zresult["global_order"] if moves else zorder.global_map(bands)

    # THE PICTURE IS ALWAYS DRAWN FROM GLOBAL RANKS, IN GLOBAL MODE.
    # Not a special case for edited z: a global rank IS the position of an element in the
    # group-mode draw sequence, so with nothing edited the two modes render identically (checked
    # pixel for pixel on 60 candidates). With an order edit it is the only mode that can show a
    # move past an element from an earlier turn, so there is no reason to keep two pictures.
    shown_chunks = [zorder.renumber(c, gmap) for c in prev_chunks + [edited_text]]

    # The predictor keeps its own numbering -- `order` as a rank within the group is what the
    # checkpoint was trained to read and write.
    pred_chunks = ([zorder.renumber(c, zresult["group_order"]) for c in prev_chunks] if moves
                   else prev_chunks)
    pred_text = zorder.renumber(edited_text, zresult["group_order"]) if moves else edited_text

    rendered = None
    if do_render and (edited_text.strip() != base_text.strip() or moves):
        rendered = actions.render_chunks(case, shown_chunks,
                                         os.path.join(cdir, "edited.png"),
                                         order_mode="global")

    row = {
        "case": case.label,
        "design_id": case.design_id,
        "turn": case.turn,
        "n_candidates": len(case.candidates),
        "original_choice": case.original_choice,
        "choice": chosen,
        "agrees_with_run": (case.original_choice == chosen),
        # the run numbered its labels by pool position; the lab numbers by candidate index, so a
        # filtered pool means the two prompts asked about differently-numbered pictures
        "run_labels_shifted": case.run_labels_were_shifted,
        "reason": decision["reason"],
        "mode": decision["mode"],
        "action": decision.get("action"),
        "retry_reason": decision.get("retry_reason") or "",
        "layout_instruction": decision.get("layout_instruction") or "",
        "reinforced_plan": decision.get("reinforced_plan"),
        "n_edits": len(decision["edits"]),
        "edits_applied": applied,
        "plan_patch": decision["plan"],
        "edited": bool(rendered),
        "edited_png": rendered,
        "order_moves": moves or None,
        # the global ranks the judge asked for (what the picture shows) and the group ranks the
        # predictor is given; `unreachable` marks elements whose group rank cannot encode the move,
        # which affects only those numbers, never the render
        "zorder": zresult,
        "chosen_png": case.candidates[chosen].png,
        **{k: v for k, v in info.items() if k in ("backend", "model", "seconds", "error",
                                                  "finish_reason", "dropped_fields")},
    }
    if info.get("usage"):
        row["tokens"] = info["usage"].get("total_tokens")
        row["usage"] = info["usage"]

    # `retry_with_feedback` is a claim about the Predictor, not the plan, so the only way to see
    # whether it was right is to ask the Predictor again with the rewritten instruction.
    instruction = decision.get("layout_instruction") or ""
    if retry_runner is not None and decision.get("action") == "retry_with_feedback" and instruction:
        row["retry"] = retry_runner.run(case, instruction, n=retry_n,
                                        temperature=retry_temperature,
                                        out_dir=os.path.join(cdir, "retry"),
                                        order_mode=order_mode,
                                        history=pred_chunks if moves else None,
                                        history_render=shown_chunks[:-1] if moves else None)
    with open(os.path.join(cdir, "decision.json"), "w", encoding="utf-8") as fh:
        json.dump({**row, "raw": raw, "edits": decision["edits"]}, fh, ensure_ascii=False, indent=2)
    if pred_text.strip() != base_text.strip():
        with open(os.path.join(cdir, "edited.txt"), "w", encoding="utf-8") as fh:
            fh.write(pred_text)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=DEFAULT_RUN, help="a finished pipeline output directory")
    ap.add_argument("--prompt", default="01_choose.txt",
                    help="file in JUDGE_DEBUG/prompts, or a path")
    ap.add_argument("--out", default=None, help="default: JUDGE_DEBUG/OUT/<prompt stem>")
    ap.add_argument("--backend", choices=("vllm", "openai"), default="vllm")
    ap.add_argument("--model", default=None,
                    help="vllm: the served name (default: whatever /v1/models reports). "
                         "openai: e.g. gpt-5")
    ap.add_argument("--vllm-url", default="http://127.0.0.1:18011")
    ap.add_argument("--openai-key", default=None)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--designs", nargs="*", default=None, help="directory names to restrict to")
    ap.add_argument("--all-turns", action="store_true",
                    help="include turns whose candidates are byte-identical (they carry no signal)")
    ap.add_argument("--no-render", action="store_true", help="skip re-rendering edited turns")
    a = ap.parse_args()

    model = a.model
    if a.backend == "vllm":
        probe = backends.VLLMBackend(model or "", url=a.vllm_url)
        served = probe.served_models()
        if not served:
            raise SystemExit(f"no vLLM server at {a.vllm_url} "
                             f"(start one with PIPELINE_NEW/servers/run_judge.sh)")
        if not model:
            model = served[0]
        elif model not in served:
            print(f"[warn] {model!r} is not served here; available: {served}")
    elif not model:
        model = "gpt-5"

    backend = backends.make_backend(a.backend, model=model, vllm_url=a.vllm_url,
                                    openai_key=a.openai_key, temperature=a.temperature,
                                    max_tokens=a.max_tokens)
    template = load_prompt(a.prompt)
    stem = os.path.splitext(os.path.basename(a.prompt))[0]
    out_dir = a.out or os.path.join(HERE, "OUT", f"{stem}__{a.backend}")
    os.makedirs(out_dir, exist_ok=True)
    order_mode = actions.run_order_mode(a.run)

    print(f"[judge-debug] {a.backend}:{model}  prompt={a.prompt}  order_mode={order_mode}")
    print(f"[judge-debug] run={a.run}\n[judge-debug] out={out_dir}\n")

    rows, t0 = [], time.time()
    for case in cases_mod.iter_cases(a.run, designs=a.designs, limit=a.limit,
                                     only_distinct=not a.all_turns):
        row = run_case(case, template, backend, out_dir, order_mode=order_mode,
                       do_render=not a.no_render)
        rows.append(row)
        flag = "=" if row["agrees_with_run"] else "*"
        if row["run_labels_shifted"]:
            flag = "?"          # the run's own numbering differed; the comparison is not like-for-like
        edit = f"  edits={row['n_edits']}" if row["n_edits"] else ""
        err = f"  ERROR {row['error'][:60]}" if row.get("error") else ""
        print(f"  {flag} {row['case']:44} run={row['original_choice']} -> {row['choice']}"
              f"  [{row['mode']}]{edit}{err}  {row.get('seconds', 0)}s")

    with open(os.path.join(out_dir, "summary.jsonl"), "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = len(rows)
    if not n:
        print("\nno cases matched")
        return
    agree = sum(r["agrees_with_run"] for r in rows)
    edited = sum(r["edited"] for r in rows)
    failed = sum(bool(r.get("error")) for r in rows)
    unparsed = sum(r["mode"] in ("fallback", "unparsed") for r in rows)
    print(f"\n{n} cases in {time.time()-t0:.0f}s")
    print(f"  same choice as the run : {agree}/{n} ({agree/n:.0%})")
    print(f"  produced edits         : {edited}/{n}")
    print(f"  unparsable replies     : {unparsed}/{n}")
    print(f"  request failures       : {failed}/{n}")
    print(f"\nsummary: {os.path.join(out_dir, 'summary.jsonl')}")
    print(f"browse:  python JUDGE_DEBUG/serve_judge_debug.py --run {a.run} --out {out_dir}")


if __name__ == "__main__":
    main()

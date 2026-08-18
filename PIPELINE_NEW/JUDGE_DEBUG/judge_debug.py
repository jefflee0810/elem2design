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
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import renderer_env  # noqa: E402,F401  -- pin flags before opencole is imported

import actions  # noqa: E402
import backends  # noqa: E402
import cases as cases_mod  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPT_DIR = os.path.join(HERE, "prompts")
DEFAULT_RUN = "/data/jaeho/jaeho/RESULTS/PIPELINE_TEST/qwen3_vl_pixel"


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


def build_prompt(case, template: str, *, with_previous: bool = True) -> tuple[str, list[str]]:
    """(prompt text, image paths in slot order)."""
    images: list[str] = []
    prev_block = ""
    if with_previous and case.previous_canvas:
        prev_block = "[CANVAS BEFORE THIS TURN]\n<image>\n"
        images.append(case.previous_canvas)

    blocks = []
    for c in case.candidates:
        blocks.append(f"[CANDIDATE {c.k}]\n<image>\n")
        images.append(c.png)

    text = render_template(template, {
        "canvas_width": case.canvas[0],
        "canvas_height": case.canvas[1],
        "current_group": json.dumps(case.plan, ensure_ascii=False, indent=2),
        "target_group_elements": case.target_lines(),
        "candidate_block": "\n".join(blocks),
        "candidate_elements": case.candidate_text_block(),
        "accepted_elements": case.accepted_text.strip(),
        "previous_canvas_block": prev_block,
        "n_candidates": len(case.candidates),
        "max_candidate": len(case.candidates) - 1,
    })
    # a template that never mentions $previous_canvas_block still gets the picture, first
    if prev_block and "[CANVAS BEFORE THIS TURN]" not in text:
        text = prev_block + "\n" + text

    # Every `<image>` is filled positionally, so a stray one silently shifts every picture down by
    # one and leaves the last candidate blank. That is exactly what `asset=<image>` in the element
    # inventory used to do to the pipeline's judge, on 67% of its turns. Fail loudly instead.
    slots = text.count("<image>")
    if slots != len(images):
        raise ValueError(
            f"{case.label}: prompt has {slots} <image> slots but {len(images)} images. "
            f"A slot with no picture shifts every later image. Check the template for a literal "
            f"'<image>' outside $candidate_block / $previous_canvas_block."
        )
    return text, images


def run_case(case, template, backend, out_dir, *, order_mode=None, do_render=True) -> dict:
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
    edited_text, applied = (base_text, [])
    if decision["edits"]:
        edited_text, applied = actions.apply_edits(base_text, decision["edits"])

    rendered = None
    if do_render and edited_text.strip() != base_text.strip():
        rendered = actions.render(case, edited_text, os.path.join(cdir, "edited.png"),
                                  order_mode=order_mode)

    row = {
        "case": case.label,
        "design_id": case.design_id,
        "turn": case.turn,
        "n_candidates": len(case.candidates),
        "original_choice": case.original_choice,
        "choice": chosen,
        "agrees_with_run": (case.original_choice == chosen),
        "reason": decision["reason"],
        "mode": decision["mode"],
        "n_edits": len(decision["edits"]),
        "edits_applied": applied,
        "plan_patch": decision["plan"],
        "edited": bool(rendered),
        "edited_png": rendered,
        "chosen_png": case.candidates[chosen].png,
        **{k: v for k, v in info.items() if k in ("backend", "model", "seconds", "error",
                                                  "finish_reason")},
    }
    if info.get("usage"):
        row["tokens"] = info["usage"].get("total_tokens")
    with open(os.path.join(cdir, "decision.json"), "w", encoding="utf-8") as fh:
        json.dump({**row, "raw": raw, "edits": decision["edits"]}, fh, ensure_ascii=False, indent=2)
    if edited_text.strip() != base_text.strip():
        with open(os.path.join(cdir, "edited.txt"), "w", encoding="utf-8") as fh:
            fh.write(edited_text)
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

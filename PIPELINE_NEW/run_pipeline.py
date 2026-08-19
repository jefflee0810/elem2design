"""Orchestrator: planner -> predictor (N samples) -> judge, one group per turn.

    source setup_env.sh
    export CUDA_VISIBLE_DEVICES=5          # before torch is imported
    cd /home/cvlab19/project/jaeho/elem2design
    python PIPELINE_NEW/run_pipeline.py --split test --ids <id> --n 3 --out-dir <dir>

The predictor runs in this process; the planner is launched as its own process (see
`planner_session`) and the judge is an HTTP service in env `e2d_junhwan`.

Every turn writes its exact inputs and outputs under `<out-dir>/<design_id>/turn_NN/`, so any turn
can be replayed or inspected without rerunning the models.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def _select_predictor_gpu(argv):
    """Pin this process to the predictor's GPU before anything imports torch.

    The planner runs in its own process (see planner_session for why), so this one needs a single
    device. Argparse runs long after the first torch import, hence the raw scan of argv.
    """
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        return                                  # caller pinned it; respect that
    for i, a in enumerate(argv):
        if a == "--predictor-gpu":
            os.environ["CUDA_VISIBLE_DEVICES"] = argv[i + 1]
            return
        if a.startswith("--predictor-gpu="):
            os.environ["CUDA_VISIBLE_DEVICES"] = a.split("=", 1)[1]
            return
    os.environ["CUDA_VISIBLE_DEVICES"] = "5"


def _renderer_overrides(argv):
    """Read the renderer flags out of argv, before opencole freezes them at import.

    Values are the strings the renderer itself parses: WRAP_TEXT treats "0" as off and anything
    else (including unset) as on, while the other two need "1" to be on and are unset otherwise.
    """
    spec = {"--wrap-text": ("OPENCOLE_WRAP_TEXT", "1", "0"),
            "--extra-fonts": ("OPENCOLE_EXTRA_FONTS", "1", None),
            "--apply-opacity": ("OPENCOLE_APPLY_OPACITY", "1", None)}
    out = {}
    for flag, (env, on, off) in spec.items():
        val = None
        if flag in argv:
            val = argv[argv.index(flag) + 1]
        else:
            for a in argv:
                if a.startswith(flag + "="):
                    val = a.split("=", 1)[1]
        if val is None:
            continue
        if val not in ("on", "off"):
            raise SystemExit(f"{flag} takes on|off, got {val!r}")
        out[env] = on if val == "on" else off
    return out


_select_predictor_gpu(sys.argv)

from common import renderer_env  # noqa: E402  -- must precede any opencole import

renderer_env.pin(_renderer_overrides(sys.argv))

from clients_planner import PlannerClient  # noqa: E402
from common import design_data, parsing, wrap_fit  # noqa: E402
from common import prompt_render as pr  # noqa: E402
from common import render_util  # noqa: E402
from common.render_util import chunk, render_prediction  # noqa: E402
from judge_client import JudgeClient  # noqa: E402


def _write(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def _dump(path: str, obj) -> None:
    _write(path, json.dumps(obj, ensure_ascii=False, indent=2))


def gt_text_attrs(record) -> dict:
    """Ground-truth typography per element, used to repair a partial text prediction.

    An element missing any of these is dropped silently by the renderer's schema, so filling them is
    what keeps a nearly-good prediction from losing the element entirely.
    """
    out: dict[int, dict] = {}
    try:
        import datasets as ds
        from layoutlib.hfds import hfds_factory, hfds_helper_factory

        ds.disable_progress_bars()
        dd = hfds_factory("crello")
        split = record.split
        idx = {x: i for i, x in enumerate(dd[split]["id"])}
        if record.design_id not in idx:
            return out
        helper = hfds_helper_factory("crello", features=dd[split].features)
        ex = dd[split][idx[record.design_id]]
        fam = helper.features["font"].feature
        align = helper.features["text_align"].feature
        import re

        cm = {}
        for i, p in enumerate(record.render_image):
            m = re.search(r"ele_(\d+)\.png", p)
            if m:
                cm[i] = int(m.group(1))
        for i, ci in cm.items():
            if record.is_image(i) or ci >= ex["length"]:
                continue
            f = ex["font"][ci]
            a = ex["text_align"][ci]
            out[i] = {
                "color": list(ex["color"][ci]) if ex["color"][ci] is not None else [0, 0, 0],
                "angle": float(ex["angle"][ci] or 0),
                "font_size": int(ex["font_size"][ci] or 32),
                "text_align": align.int2str(a) if isinstance(a, int) else str(a),
                "line_height": float(ex["line_height"][ci] or 1.0),
                "font": fam.int2str(f) if isinstance(f, int) else str(f),
                "capitalize": "true" if ex["capitalize"][ci] else "false",
                "letter_spacing": float(ex["letter_spacing"][ci] or 0.0),
            }
    except Exception as exc:
        print(f"[gt_attrs] unavailable ({exc}); falling back to generic defaults")
    return out


def _plans_md(record, log, out_dir) -> str:
    """One readable file with every turn's plan, so the run can be reviewed without opening N jsons."""
    out = [f"# {record.design_id}  ({record.canvas_width}x{record.canvas_height}, "
           f"{len(record.element_ids)} elements)\n"]
    for entry in log:
        t = entry["turn"]
        try:
            plan = json.load(open(os.path.join(out_dir, f"turn_{t:02d}", "planner_plan.json")))
        except Exception:
            continue
        tp, forced = plan["turn_plan"], plan.get("forced")
        out.append(f"\n## turn {t:02d} — group {tp['group_id']} · {tp['role']}"
                   f"{'  **[PLANNER FALLBACK]**' if forced else ''}\n")
        out.append(f"- elements: {tp['elements']}  → placed {entry['placed']}, "
                   f"remaining {entry['remaining']}")
        out.append(f"- chosen candidate {entry['chosen']} ({entry['judge_mode']}), "
                   f"coverage {entry['coverage']}")
        if plan.get("repairs"):
            out.append(f"- repairs: {plan['repairs']}")
        out.append(f"\n**layout_instruction**\n\n> {tp['layout_instruction']}\n")
        r = tp.get("rationale") or {}
        for k in ("why_this_group", "why_now", "why_this_layout"):
            if r.get(k):
                out.append(f"- *{k}*: {r[k]}")
    return "\n".join(out) + "\n"


def run_design(record, session_factory, planner: PlannerClient, judge: JudgeClient,
               args, out_dir: str) -> dict:
    t_start = time.time()
    os.makedirs(out_dir, exist_ok=True)
    _dump(os.path.join(out_dir, "meta.json"), record.meta())

    session = session_factory(record)
    attrs = gt_text_attrs(record)

    remaining = list(record.element_ids)
    used_group_ids: set[int] = set()
    planner_turns: list[dict] = []
    pred_accum = ""
    canvas_path: str | None = None
    log: list[dict] = []
    fallbacks = 0
    max_turns = args.max_turns or (len(record.element_ids) + 4)
    stalled = 0

    for turn in range(max_turns):
        if not remaining:
            break
        tdir = os.path.join(out_dir, f"turn_{turn:02d}")
        os.makedirs(tdir, exist_ok=True)
        t0 = time.time()

        # ---------------------------------------------------------------- planner
        if turn == 0:
            user_text, images = pr.planner_first_turn(record)
        else:
            user_text, images = pr.planner_continue_turn(record, remaining, canvas_path)
        missing = [p for p in images if not os.path.exists(p)]
        if missing:
            raise RuntimeError(
                f"turn {turn}: {len(missing)} planner image(s) missing, first={missing[0]!r}. "
                "Paths are resolved by the planner server process, so they must be absolute."
            )
        planner_turns.append({"user_text": user_text, "images": images})
        _write(os.path.join(tdir, "planner_prompt.txt"), user_text)
        _dump(os.path.join(tdir, "planner_images.json"), images)

        plan, repairs, raw, retries = None, [], "", 0
        for attempt in range(args.planner_retries + 1):
            temp = 0.0 if attempt == 0 else 0.7  # a greedy retry would repeat the same string
            try:
                raw = planner.plan(record.design_id, planner_turns, temperature=temp)
            except Exception as exc:
                raw = ""
                repairs.append(f"http:{exc}")
            plan, rep = parsing.parse_turn_plan(
                raw, remaining=remaining, used_group_ids=used_group_ids, turn=turn
            )
            repairs += rep
            retries = attempt
            if plan:
                break
        forced = False
        if plan is None:
            plan = parsing.forced_plan(remaining, used_group_ids, record, turn)
            forced = True
            fallbacks += 1
        _write(os.path.join(tdir, "planner_raw.txt"), raw)
        _dump(os.path.join(tdir, "planner_plan.json"),
              {"turn_plan": plan, "repairs": repairs, "retries": retries, "forced": forced})
        planner_turns[-1]["assistant_text"] = json.dumps({"turn_plan": plan}, ensure_ascii=False)

        target = plan["elements"]

        # ---------------------------------------------------------------- predictor
        cands, pred_text, pred_images = session.sample(
            plan, target, n=args.n,
            temperature=args.predictor_temperature, top_p=args.predictor_top_p,
        )
        _write(os.path.join(tdir, "predictor_prompt.txt"), pred_text)
        _dump(os.path.join(tdir, "predictor_images.json"), pred_images)

        parsed, renders, widened = [], [], []
        for k, c in enumerate(cands):
            _write(os.path.join(tdir, f"cand_{k}.txt"), c)
            cand = parsing.sanitize_prediction(c, target, record, attrs)
            if args.fill_missing == "center":
                parsing.fill_missing(cand, target, record, attrs, next_order=900 + turn * 10)
            if args.fix_wrap == "widen":
                # a box too narrow for its text gets shredded into extra lines by wrap-to-fit;
                # widening is done BEFORE the render so the judge compares corrected candidates
                widened.append(wrap_fit.widen(cand, target, record,
                                              threshold=args.wrap_threshold,
                                              canvas_width=record.canvas_width))
            parsed.append(cand)
            img = render_prediction(pred_accum + chunk(cand.line), record)
            p = os.path.join(tdir, f"cand_{k}.png")
            img.save(p)
            renders.append(p)

        # ---------------------------------------------------------------- judge
        # EVERY candidate is judged, whatever its coverage. There used to be a gate here that only
        # passed the candidates tied at the best coverage, on the theory that one which dropped an
        # element could look tidier and win on aesthetics. The judge now sees each element's source
        # artwork, so "is anything missing" is something it can check directly -- and pre-filtering
        # meant the labels were pool positions rather than candidate indices. With no filtering,
        # `[CANDIDATE k]` is always cand_k.png.
        pool = list(range(len(parsed)))
        if len(set(c.line for c in parsed)) == 1:
            # not a gate: identical candidates make the question meaningless, so skip the call
            chosen, jinfo = 0, {"mode": "identical_candidates", "prompt": "", "raw": ""}
        else:
            # the group's image elements, in element order -- these fill the `asset=<image>`
            # slots the inventory opens, and must be in the same order as those lines
            assets = [os.path.join(design_data.ELEMENT_ROOT, record.render_image[i])
                      for i in target if record.is_image(i)]
            chosen, jinfo = judge.choose(
                plan, record.canvas_width, record.canvas_height,
                pr.predictor_element_lines(target, record.render_text), renders,
                previous_canvas=canvas_path, asset_paths=assets,
                candidate_ids=pool,
            )
        _write(os.path.join(tdir, "judge_prompt.txt"), jinfo.get("prompt", ""))
        _write(os.path.join(tdir, "judge_raw.txt"), jinfo.get("raw", ""))
        # `chosen` is the cand_*.png index, and so is every `[CANDIDATE k]` in the prompt -- the
        # two cannot drift now that all candidates are judged and labelled by index. Coverage is
        # recorded rather than acted on, so a judge preferring incomplete candidates is visible.
        _dump(os.path.join(tdir, "judge.json"),
              {"chosen": chosen, "pool": pool, "mode": jinfo.get("mode"),
               "error": jinfo.get("error"),
               "assets_trimmed": jinfo.get("assets_trimmed", 0),
               "coverage": [c.coverage for c in parsed]})
        if any(widened):
            _dump(os.path.join(tdir, "wrap_fix.json"),
                  {"threshold": args.wrap_threshold,
                   "candidates": {str(k): v for k, v in enumerate(widened) if v}})
            unresolved = [c for v in widened for c in v if not c["resolved"]]
            if unresolved:
                print(f"    [wrap] {len(unresolved)} element(s) still wrapping after widening: "
                      f"{[(c['index'], c['ratio_after']) for c in unresolved]}")
        _dump(os.path.join(tdir, "cand_meta.json"),
              {"distinct": len(set(c.line for c in parsed)),
               "candidates": [c.meta() for c in parsed]})

        # ---------------------------------------------------------------- commit
        best = parsed[chosen]
        pred_accum += chunk(best.line)
        _write(os.path.join(tdir, "accepted.txt"), best.line)
        canvas_path = os.path.join(tdir, "canvas.png")
        shutil.copyfile(renders[chosen], canvas_path)
        session.accept(cands[chosen], canvas_path)

        placed = [e["index"] for e in best.elements]
        before = len(remaining)
        remaining = [i for i in remaining if i not in set(placed)]
        used_group_ids.add(plan["group_id"])
        stalled = stalled + 1 if len(remaining) == before else 0

        log.append({
            "turn": turn, "group_id": plan["group_id"], "role": plan["role"],
            "elements": target, "placed": placed, "forced": forced, "retries": retries,
            "repairs": repairs, "chosen": chosen, "judge_mode": jinfo.get("mode"),
            "coverage": [round(c.coverage, 3) for c in parsed],
            "filled": best.filled, "remaining": len(remaining),
            "seconds": round(time.time() - t0, 1),
        })
        flag = "  [PLANNER FALLBACK]" if forced else (f"  [retry x{retries}]" if retries else "")
        print(f"  turn {turn:02d}  group {plan['group_id']} {plan['role']:<20} "
              f"elems={target} chosen={chosen}({jinfo.get('mode')}) "
              f"remaining={len(remaining)}{flag}")

        if stalled >= 2 and remaining:
            forced_e = min(remaining)
            remaining.remove(forced_e)
            fallbacks += 1
            print(f"  turn {turn:02d}  no progress twice; dropping element {forced_e}")

    _write(os.path.join(out_dir, "plans.md"), _plans_md(record, log, out_dir))
    _write(os.path.join(out_dir, "prediction.txt"), pred_accum)
    final = render_prediction(pred_accum, record)
    final.save(os.path.join(out_dir, "final.png"))
    summary = {
        "design_id": record.design_id, "split": record.split,
        "turns": len(log), "n_elements": len(record.element_ids),
        "assigned": len(record.element_ids) - len(remaining),
        "unassigned": remaining, "fallbacks": fallbacks,
        "seconds": round(time.time() - t_start, 1),
    }
    _dump(os.path.join(out_dir, "log.json"), {"summary": summary, "turns": log})
    return summary


def _check_served(args):
    """Abort if a server is answering with a different model than the run asked for.

    Both servers outlive any single run, so the cheap mistake is pointing a sweep at a stale one and
    only noticing in the results. `/health` (planner) and `/v1/models` (judge) both report identity.
    """
    import json
    import urllib.request

    def get(url):
        with urllib.request.urlopen(url, timeout=20) as r:
            return json.load(r)

    if args.planner_url and args.planner_model:
        try:
            served = get(f"{args.planner_url.rstrip('/')}/health").get("model", "")
        except Exception as exc:
            raise SystemExit(f"planner unreachable at {args.planner_url}: {exc}")
        if os.path.abspath(served) != os.path.abspath(args.planner_model):
            raise SystemExit(f"planner serves {served!r} but --planner-model is "
                             f"{args.planner_model!r}; restart the server or drop the flag")
        print(f"[planner] serving {served}")

    try:
        names = [m["id"] for m in get(f"{args.judge_url.rstrip('/')}/v1/models").get("data", [])]
    except Exception:
        names = None
    if names is not None and args.judge_model not in names:
        raise SystemExit(f"judge serves {names} but --judge-model is {args.judge_model!r}")
    if names:
        print(f"[judge] serving {args.judge_model}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--first-n", type=int, default=0, help="dataset order, from --start")
    ap.add_argument("--start", type=int, default=0, help="skip this many designs first")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--planner-gpu", type=int, default=4,
                    help="GPU for the planner server this script launches")
    ap.add_argument("--planner-port", type=int, default=18010)
    ap.add_argument("--predictor-gpu", type=int, default=5,
                    help="GPU for the predictor, loaded in this process")
    ap.add_argument("--n", type=int, default=3, help="predictor samples per turn")
    ap.add_argument("--max-turns", type=int, default=0)
    # --- predictor: loaded in this process
    ap.add_argument("--predictor-model", default=None,
                    help="checkpoint dir; defaults to predictor_session.DEFAULT_MODEL")
    ap.add_argument("--predictor-temperature", type=float, default=1.0)
    ap.add_argument("--predictor-top-p", type=float, default=0.95)
    # --- planner: loaded in this process by default, on its own GPU
    ap.add_argument("--planner-model", default=None,
                    help="planner checkpoint; defaults to planner_server.DEFAULT_MODEL")
    ap.add_argument("--planner-url", default=None,
                    help="use a separately launched planner server instead of loading it here; "
                         "--planner-model is then checked against what it serves")
    ap.add_argument("--planner-retries", type=int, default=2)
    # --- judge: vLLM's served name, checked against /v1/models
    ap.add_argument("--judge-url", default="http://127.0.0.1:18011")
    ap.add_argument("--judge-model", default="qwen3.5-9b-judge")
    # renderer: defaults reproduce the canvases the models trained on. Changing one means the
    # model sees a different picture than it did in training, so it is a deliberate act.
    ap.add_argument("--wrap-text", choices=("on", "off"), default="on")
    ap.add_argument("--extra-fonts", choices=("on", "off"), default="on")
    ap.add_argument("--apply-opacity", choices=("on", "off"), default="off",
                    help="predictions carry no opacity, so this only matters for GT-style renders")
    # must match what the predictor checkpoint was trained to emit -- see common/render_util.py.
    # Getting it wrong renders every layer in the wrong z, and the canvas still looks plausible.
    ap.add_argument("--order-mode", choices=render_util.ORDER_MODES, default=render_util.GLOBAL,
                    help="global: `order` is a design-wide z-rank, sort the whole prediction "
                         "(PIPELINE_NEW_PIXEL). group: `order` ranks within a group and the turn "
                         "sequence stacks the groups (predictor_train_IG_order_pixel_sorted)")
    ap.add_argument("--fill-missing", choices=["center", "none"], default="center")
    # A predicted width narrower than its text makes wrap-to-fit add lines the element was not
    # written with, and it renders 1.5-2x taller than the box predicted for it. `widen` grows the
    # box to hold the text unwrapped -- see common/wrap_fit.py for how the threshold is calibrated.
    ap.add_argument("--fix-wrap", choices=("off", "widen"), default="off",
                    help="widen text boxes whose width forces unintended wrapping")
    ap.add_argument("--wrap-threshold", type=float, default=wrap_fit.DEFAULT_THRESHOLD,
                    help="wrapped ink height / predicted height above which the width is judged "
                         f"too narrow (default {wrap_fit.DEFAULT_THRESHOLD}; GT never exceeds 1.0)")
    ap.add_argument("--intention-map", default=None)
    ap.add_argument("--reference-json", default=None,
                    help="retrieval ablation: a predictor-format json whose `image` lists carry "
                         "the retrieved references; only their ids are used, so the pictures come "
                         "from the same place as the default set")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-wait", action="store_true", help="skip the server readiness poll")
    args = ap.parse_args()

    # Absolute, always: canvas paths are handed to the planner/judge over HTTP and those run in
    # other processes with a different cwd. A relative --out-dir makes every continuation turn fail
    # with FileNotFoundError inside the server, which the loop then papers over with a forced plan.
    args.out_dir = os.path.abspath(args.out_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    intent = json.load(open(args.intention_map)) if args.intention_map else None
    records = design_data.load_records(args.split, args.ids, intention_map=intent,
                                      reference_json=args.reference_json)
    # Dataset order, not sorted(): `load_records` inserts in the order of *_curated_final.json and
    # dicts preserve that. Sorting alphabetically made `--first-n N` select a completely different
    # slice (only 1 of 100 designs overlapped on the test split) and broke comparability with every
    # other script here, which all slice the json list directly.
    ids = args.ids or list(records)
    # the index is the design's position in the split, not in this run, so a directory keeps the
    # same name whatever --start/--first-n slice produced it
    dataset_index = {d: i for i, d in enumerate(records)}
    if args.start:
        ids = ids[args.start:]
    if args.first_n:
        ids = ids[: args.first_n]

    os.makedirs(args.out_dir, exist_ok=True)
    managed = None
    if args.planner_url:
        planner = PlannerClient(args.planner_url)
    else:
        from planner_session import ManagedPlanner
        managed = ManagedPlanner(gpu=args.planner_gpu, port=args.planner_port,
                                 model=args.planner_model,
                                 log_path=os.path.join(args.out_dir, "planner_server.log"))
        managed.wait_ready()
        planner = PlannerClient(managed.url)
    judge = JudgeClient(args.judge_url, args.judge_model)
    if not args.no_wait:
        if not planner.ready():
            raise SystemExit("planner server not ready")
        if not judge.ready():
            print("[warn] judge not ready; candidates will fall back to index 0")

    _check_served(args)
    lim = judge.limits
    print(f"[judge] images per request: {judge.max_images} "
          f"(server limit {lim['by_count']}, context allows {lim['by_context']} at "
          f"{lim['max_side']}px = {lim['image_tokens']} tok/image)")
    if judge.max_images < 30:
        print(f"[judge] a group with many image elements will have assets trimmed. "
              f"Raise --max-len on run_judge.sh, or lower JUDGE_IMAGE_SIDE, to fit more.")
    render_util.set_order_mode(args.order_mode)
    print(f"[renderer] {renderer_env.values()}")
    print(f"[renderer] order mode: {args.order_mode}")
    # the two backends live in different envs (llava pins transformers 4.44.2, qwen needs 5.3.0)
    # and emit different coordinates: llava `pos_N` tokens, qwen raw pixels
    from predictor_session import DEFAULT_MODEL, QwenPredictorSession, load_predictor

    model_path = args.predictor_model or DEFAULT_MODEL
    proc, model = load_predictor(model_path, device="cuda")
    make_session = lambda r: QwenPredictorSession(model, proc, r)  # noqa: E731

    _dump(os.path.join(args.out_dir, "run_config.json"), {
        "argv": sys.argv, "split": args.split, "n": args.n,
        "predictor_model": model_path,
        "planner_model": args.planner_model, "planner_url": args.planner_url,
        "planner_gpu": args.planner_gpu, "predictor_gpu": args.predictor_gpu,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "judge_url": args.judge_url, "judge_model": args.judge_model,
        "predictor_temperature": args.predictor_temperature,
        "renderer": renderer_env.values(),
        "order_mode": args.order_mode,
        "reference_json": args.reference_json,
        # designs the ablation file did not cover, which therefore kept the DEFAULT references --
        # they are not part of the ablation and should be dropped when comparing runs
        "reference_fallbacks": getattr(design_data.load_records, "last_reference_fallbacks", []),
        "fix_wrap": args.fix_wrap,
        "wrap_threshold": args.wrap_threshold,
        "order": "dataset (curated_final.json)",   # design iteration order, unrelated to z
        "prompt_sha256": {p: pr.prompt_sha256(p) for p in
                          (pr.PLANNER_FIRST, pr.PLANNER_CONTINUE, pr.PREDICTOR_FIRST,
                           pr.PREDICTOR_CONTINUE, pr.JUDGE)},
    })

    summary_path = os.path.join(args.out_dir, "summary.jsonl")
    for n, did in enumerate(ids, 1):
        rec = records.get(did)
        out_dir = os.path.join(args.out_dir, f"{dataset_index.get(did, n - 1)}_{did}")
        if rec is None:
            print(f"[{n}/{len(ids)}] {did}: not found, skipping")
            continue
        if not rec.reference_paths:
            print(f"[{n}/{len(ids)}] {did}: no Top-5 references, skipping")
            with open(summary_path, "a") as fh:
                fh.write(json.dumps({"design_id": did, "error": "no_references"}) + "\n")
            continue
        if args.resume and os.path.exists(os.path.join(out_dir, "final.png")):
            print(f"[{n}/{len(ids)}] {did}: done already")
            continue
        print(f"[{n}/{len(ids)}] {did}  {len(rec.element_ids)} elements")
        try:
            s = run_design(
                rec, make_session,
                planner, judge, args, out_dir,
            )
        except Exception as exc:
            import traceback

            traceback.print_exc()
            s = {"design_id": did, "error": f"{type(exc).__name__}: {exc}"}
        with open(summary_path, "a") as fh:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")
        print(f"      -> {s}")


if __name__ == "__main__":
    main()

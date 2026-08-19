"""Stage-by-stage checks. Each stage isolates one failure mode; run them in order.

    python PIPELINE_NEW/smoke.py --stage prompt      # no GPU, no servers
    python PIPELINE_NEW/smoke.py --stage render      # needs env e2d
    python PIPELINE_NEW/smoke.py --stage predictor   # needs env e2d + GPU
    python PIPELINE_NEW/smoke.py --stage planner     # needs the planner server
    python PIPELINE_NEW/smoke.py --stage judge       # needs the judge server

`prompt` is the important one: it rebuilds a real training sample's turns from our formatters and
compares them to the SFT json. If it passes, the prompt text and the image ordering are provably the
ones the two models were trained on. Every later stage assumes it passed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import renderer_env  # noqa: E402  -- must precede any opencole import

from common import design_data, prompt_render as pr  # noqa: E402

TRAIN_DIR = "/home/cvlab19/project/junhwan/POSTERGEN/data/train"
PLANNER_TRAIN = f"{TRAIN_DIR}/planner_train.json"
# GT to render back. Which file is right depends on what `order` means, so it is keyed by the
# render's order mode -- rendering group-order GT as global order (or vice versa) stacks the layers
# wrong and the stage would "pass" on a wrong picture.
PREDICTOR_TRAIN_BY_ORDER = {
    "global": f"{TRAIN_DIR}/predictor_train.json",
    "group": f"{TRAIN_DIR}/predictor_train_IG_order_pixel_sorted.json",
}
PREDICTOR_TRAIN = PREDICTOR_TRAIN_BY_ORDER["global"]
DEFAULT_ID = "592d203395a7a863ddcd9df1"

OK, BAD = "  ok  ", "  FAIL"


def _report(name, ok, detail=""):
    print(f"{OK if ok else BAD}  {name}{('  — ' + detail) if detail and not ok else ''}")
    return ok


def _find(path, design_id):
    for entry in json.load(open(path)):
        if entry["id"].split("__")[0] == design_id:
            return entry
    raise SystemExit(f"{design_id} not in {path}")


def _same_images(ours, gt) -> bool:
    """The SFT json stores element assets relative to `--image_folder` and references absolutely.
    We always resolve to absolute, so compare on the tail that identifies the file."""
    def key(p):
        parts = p.rstrip("/").split("/")
        return "/".join(parts[-2:])
    return [key(p) for p in ours] == [key(p) for p in gt]


def _first_mismatch(a: str, b: str) -> str:
    for k, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return f"char {k}: ours={a[max(0,k-40):k+40]!r} vs gt={b[max(0,k-40):k+40]!r}"
    return f"length {len(a)} vs {len(b)}; tail ours={a[len(b):][:80]!r} gt={b[len(a):][:80]!r}"


def stage_prompt(design_id: str) -> bool:
    rec = design_data.load_records("train", [design_id])[design_id]
    ptr = _find(PLANNER_TRAIN, design_id)
    ptd = _find(PREDICTOR_TRAIN, design_id)
    good = True

    # ---- planner turn 0
    text, images = pr.planner_first_turn(rec)
    gt_text = ptr["conversations"][0]["value"]
    good &= _report("planner turn0 text", text == gt_text, _first_mismatch(text, gt_text))
    gt_imgs = ptr["image"][: len(images)]
    good &= _report("planner turn0 images", _same_images(images, gt_imgs),
                    f"ours[:3]={images[:3]} gt[:3]={gt_imgs[:3]}")

    # ---- planner continuation (needs the GT plan to know what is still unassigned)
    plan0 = json.loads(ptr["conversations"][1]["value"])["turn_plan"]
    remaining = [i for i in rec.element_ids if i not in set(plan0["elements"])]
    canvas = ptr["image"][len(images)]
    text2, images2 = pr.planner_continue_turn(rec, remaining, canvas)
    gt_text2 = ptr["conversations"][2]["value"]
    good &= _report("planner turn2 text", text2 == gt_text2, _first_mismatch(text2, gt_text2))
    good &= _report("planner turn2 images", images2 == [canvas])

    # ---- predictor turn 0
    ptext, pimages = pr.predictor_first_turn(rec, plan0, plan0["elements"])
    gt_ptext = ptd["conversations"][0]["value"]
    good &= _report("predictor turn0 text", ptext == gt_ptext, _first_mismatch(ptext, gt_ptext))
    gt_pimgs = ptd["image"][: len(pimages)]
    good &= _report("predictor turn0 images", _same_images(pimages, gt_pimgs),
                    f"ours[:3]={pimages[:3]} gt[:3]={gt_pimgs[:3]}")

    # ---- predictor continuation
    plan1 = json.loads(_plan_from_predictor(ptd, 1))
    ptext2, pimages2 = pr.predictor_continue_turn(rec, plan1, plan1["elements"], "CANVAS.png")
    gt_ptext2 = ptd["conversations"][2]["value"]
    good &= _report("predictor turn2 text", ptext2 == gt_ptext2,
                    _first_mismatch(ptext2, gt_ptext2))

    # ---- assets on disk
    missing = design_data.missing_assets(rec)
    good &= _report(f"assets exist ({len(rec.image_element_ids)} elem + "
                    f"{len(rec.reference_paths)} ref)", not missing, f"{missing[:3]}")
    return good


def _plan_from_predictor(entry, turn_index):
    """The predictor's human turns embed the plan JSON after a `current group:` label."""
    v = entry["conversations"][turn_index * 2]["value"]
    start = v.index("current group:\n") + len("current group:\n")
    end = v.index("\n\nNow predict the current group elements:")
    return v[start:end]


def stage_render(design_id: str, order_mode: str = "global") -> bool:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    from common.render_util import render_prediction

    rec = design_data.load_records("train", [design_id])[design_id]
    ptd = _find(PREDICTOR_TRAIN_BY_ORDER[order_mode], design_id)
    accum = "".join(
        f" ##### {ptd['conversations'][2 * t + 1]['value']} $$$$$ "
        for t in range(len(ptd["conversations"]) // 2)
    )
    out = "/tmp/smoke_render.png"
    img = render_prediction(accum, rec, order_mode=order_mode)
    img.save(out)
    import numpy as np

    arr = np.asarray(img.convert("RGB"))
    ok = img.size == (rec.canvas_width, rec.canvas_height) and arr.std() > 1.0
    return _report(f"render {img.size} std={arr.std():.1f} -> {out}", ok)


def stage_predictor(design_id: str, n: int, model_path: str) -> bool:
    import re

    from predictor_session import DEFAULT_MODEL, QwenPredictorSession, load_predictor

    rec = design_data.load_records("train", [design_id])[design_id]
    ptr = _find(PLANNER_TRAIN, design_id)
    plan0 = json.loads(ptr["conversations"][1]["value"])["turn_plan"]

    proc, model = load_predictor(model_path or DEFAULT_MODEL, device="cuda")
    sess = QwenPredictorSession(model, proc, rec)
    cands, _, _ = sess.sample(plan0, plan0["elements"], n=n)
    for k, c in enumerate(cands):
        print(f"    cand{k}: {c[:160]}")

    # this checkpoint emits PIXELS -- `{"index":0,"left":216,...}` -- not pos_N tokens
    good = _report("all candidates well-formed",
                   all(re.search(r'\{"index":\s*\d+,\s*"left":\s*-?\d', c) for c in cands))
    W, H = rec.canvas_width, rec.canvas_height
    boxes = [json.loads(m) for c in cands for m in re.findall(r"\{[^{}]*\}", c)
             if '"left"' in m]
    inside = [b for b in boxes if isinstance(b.get("left"), (int, float))
              and -W <= b["left"] <= 2 * W and -H <= b["top"] <= 2 * H]
    good &= _report(f"coordinates plausible for a {W}x{H} canvas "
                    f"({len(inside)}/{len(boxes)})", boxes and len(inside) == len(boxes))
    good &= _report(f"distinct candidates = {len(set(cands))}/{n}", len(set(cands)) > 1 or n == 1)
    return good


def stage_planner(design_id: str, url: str) -> bool:
    from clients_planner import PlannerClient

    rec = design_data.load_records("train", [design_id])[design_id]
    text, images = pr.planner_first_turn(rec)
    raw = PlannerClient(url).plan(design_id, [{"user_text": text, "images": images}])
    print(f"    raw: {raw[:300]}")
    from common.parsing import parse_turn_plan

    plan, repairs = parse_turn_plan(raw, remaining=rec.element_ids, used_group_ids=set(), turn=0)
    good = _report("turn_plan parsed", plan is not None, raw[:200])
    if plan:
        good &= _report(f"role={plan['role']!r}", plan["role"] in pr.ROLES)
        good &= _report(f"elements={plan['elements']}", bool(plan["elements"]))
        print(f"    repairs: {repairs}")
    return good


def stage_judge(url: str, n: int) -> bool:
    from PIL import Image, ImageDraw

    from judge_client import JudgeClient

    paths = []
    for k in range(n):
        img = Image.new("RGB", (400, 300), "white")
        d = ImageDraw.Draw(img)
        # candidate 1 puts the box top-left as instructed; the others put it elsewhere
        box = (20, 20, 160, 90) if k == 0 else ((240, 200, 380, 270) if k == 1 else (150, 120, 290, 190))
        d.rectangle(box, fill="black")
        p = f"/tmp/smoke_judge_{k}.png"
        img.save(p)
        paths.append(p)
    plan = {
        "group_id": 0,
        "role": "title/headline block",
        "elements": [0],
        "rationale": {"why_this_group": "x", "why_now": "x", "why_this_layout": "x"},
        "layout_instruction": "Place the headline block (element 0) hard against the TOP-LEFT corner of the canvas.",
    }
    chosen, info = JudgeClient(url).choose(plan, 400, 300, "element 0: kind=image, asset=", paths)
    print(f"    raw: {info.get('raw','')[:200]}")
    return _report(f"judge chose {chosen} (expect 0), mode={info.get('mode')}", chosen == 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["prompt", "render", "predictor", "planner", "judge"])
    ap.add_argument("--design-id", default=DEFAULT_ID)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--predictor-model", default=None,
                    help="defaults to predictor_session.DEFAULT_MODEL")
    ap.add_argument("--planner-url", default="http://127.0.0.1:18010")
    ap.add_argument("--judge-url", default="http://127.0.0.1:18011")
    ap.add_argument("--order-mode", choices=sorted(PREDICTOR_TRAIN_BY_ORDER), default="global",
                    help="also selects which predictor_train json the render stage reads back")
    a = ap.parse_args()

    print(f"=== stage: {a.stage}  design: {a.design_id} ===")
    if a.stage == "prompt":
        ok = stage_prompt(a.design_id)
    elif a.stage == "render":
        ok = stage_render(a.design_id, a.order_mode)
    elif a.stage == "predictor":
        ok = stage_predictor(a.design_id, a.n, a.predictor_model)
    elif a.stage == "planner":
        ok = stage_planner(a.design_id, a.planner_url)
    else:
        ok = stage_judge(a.judge_url, a.n)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

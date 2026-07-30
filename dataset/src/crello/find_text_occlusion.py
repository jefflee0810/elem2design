"""Text elements that a LATER-drawn non-text element actually hides.

`ele_<n>.png` numbers the crello elements in draw order, so an element can only cover a text element
when its index is HIGHER. Index order plus a box intersection is not enough though: most of the
elements sitting on top of text are svg/png decorations that are largely transparent, so a box over
the text usually does not hide a single glyph. What matters is whether the glyphs still reach the
canvas.

So the ink is measured twice, with the colour-flip trick used everywhere else in this pipeline
(render the element forced BLACK, then forced WHITE, and keep the pixels that changed):

    total    the text element rendered ALONE               -> every pixel its glyphs would reach
    visible  the text element + the later non-text elements -> the pixels that survive the overlay
             whose drawn area actually meets that ink

    hidden = 1 - |visible| / |total|

Only the text element's colour is overridden, so the two renders differ solely where its glyphs
land. A semi-transparent overlay still lets the change through, which is deliberate -- it is not
hiding the text. `dimmed` counts those separately: the change survives but at under half strength.

Geometry and text come from the curated json, so this describes `crello_images_revised`.

Usage:
    source setup_env.sh curation
    python dataset/src/crello/find_text_occlusion.py \
        --json dataset/dataset/json/train_curated_final.json --split train \
        --out dataset/dataset/curation/text_occlusion_train.jsonl
"""
import argparse
import json
import math
import os
import re

os.environ.setdefault("OPENCOLE_WRAP_TEXT", "1")     # must precede the renderer import

import numpy as np                                                       # noqa: E402
from tqdm import tqdm                                                    # noqa: E402

from layoutlib.hfds import hfds_factory, hfds_helper_factory             # noqa: E402
from opencole.renderer.renderer import ExampleRenderer                   # noqa: E402

try:
    from crello.extract_tight_bbox import render_rgb
except ImportError:
    from extract_tight_bbox import render_rgb

DATASET = "crello"
_ELE_IMG = re.compile(r"ele_(\d+)\.png")
GPT_ELE = re.compile(r'\{[^{}]*?"index"[^{}]*?\}')
CANVAS_RE = re.compile(r"canvas width (\d+)px, canvas height (\d+)px")
_CANVAS_W = re.compile(r"width:?\s*(\d+)\s*px", re.IGNORECASE)
_CANVAS_H = re.compile(r"height:?\s*(\d+)\s*px", re.IGNORECASE)
THR = 25


def canvas_size(first_human):
    m = CANVAS_RE.search(first_human)
    if m:
        return int(m.group(1)), int(m.group(2))
    w, h = _CANVAS_W.search(first_human), _CANVAS_H.search(first_human)
    return (int(w.group(1)), int(h.group(1))) if w and h else (None, None)


def crello_index_map(entry):
    return {i: int(m.group(1)) for i, p in enumerate(entry.get("render_image", []))
            if (m := _ELE_IMG.search(p))}


def gpt_elements(entry):
    out = {}
    for turn in entry["conversations"]:
        if turn["from"] != "gpt":
            continue
        for m in GPT_ELE.findall(turn["value"]):
            try:
                o = json.loads(m)
            except Exception:
                continue
            if "font" in o and "index" in o:
                out[o["index"]] = o
    return out


def subset(example, keep):
    """An example holding only `keep`, in that order, so nothing else is drawn."""
    n = example["length"]
    s = {}
    for k, v in example.items():
        s[k] = [v[i] for i in keep] if isinstance(v, list) and len(v) == n else v
    s["length"] = len(keep)
    return s


def drawn_aabb(ex, i, W, H):
    """Axis-aligned bounds of element i's drawn rect in pixels, rotation included.

    An image is drawn into exactly its rect -- unlike text, which spills -- so this is tight and
    safe to prefilter with.  The renderer translates to (left, top) then rotates about (w/2, h/2),
    so the corners turn about the rect centre.
    """
    l, t = ex["left"][i] * W, ex["top"][i] * H
    w, h = ex["width"][i] * W, ex["height"][i] * H
    cx, cy = l + w / 2.0, t + h / 2.0
    a = math.radians(float(ex["angle"][i] or 0.0))
    ca, sa = math.cos(a), math.sin(a)
    xs, ys = [], []
    for px, py in ((l, t), (l + w, t), (l, t + h), (l + w, t + h)):
        dx, dy = px - cx, py - cy
        xs.append(cx + dx * ca - dy * sa)
        ys.append(cy + dx * sa + dy * ca)
    return min(xs), min(ys), max(xs), max(ys)


def flip_delta(ex, pos, helper, renderer, ms):
    """|black render - white render| for the element at `pos`: how strongly its glyphs land."""
    b = render_rgb(ex, helper, renderer, ms, color_override=(pos, (0, 0, 0)))
    w = render_rgb(ex, helper, renderer, ms, color_override=(pos, (255, 255, 255)))
    h, wd = min(b.shape[0], w.shape[0]), min(b.shape[1], w.shape[1])
    return np.abs(b[:h, :wd].astype(np.int16) - w[:h, :wd].astype(np.int16)).max(-1)


def curated_example(entry, ex, helper, W, H, fam_feat, type_feat, text_name):
    """crello example with the curated text geometry/font substituted in (what we render)."""
    cm = crello_index_map(entry)
    rt = entry.get("render_text", [])
    gp = gpt_elements(entry)
    text = list(ex["text"])
    left, top = list(ex["left"]), list(ex["top"])
    width, height = list(ex["width"]), list(ex["height"])
    font, size = list(ex["font"]), list(ex["font_size"])
    for i, ci in cm.items():
        if ci >= ex["length"]:
            continue
        tn = type_feat.int2str(ex["type"][ci]) if isinstance(ex["type"][ci], int) else ex["type"][ci]
        if tn != text_name:
            continue
        if i < len(rt):
            text[ci] = rt[i]
        o = gp.get(i)
        if not o:
            continue
        left[ci], top[ci] = o["left"] / W, o["top"] / H
        width[ci], height[ci] = o["width"] / W, o["height"] / H
        if o.get("font"):
            try:
                font[ci] = fam_feat.str2int(o["font"])
            except Exception:
                pass
        if o.get("font_size"):
            size[ci] = float(o["font_size"])
    out = dict(ex)
    out.update(text=text, left=left, top=top, width=width, height=height, font=font, font_size=size)
    return out, cm


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--json", required=True)
    p.add_argument("--split", required=True, choices=["train", "test", "validation"])
    p.add_argument("--out", required=True)
    p.add_argument("--min-hidden", type=float, default=0.02, help="record from this hidden fraction")
    p.add_argument("--only-ids", default=None)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=0)
    args = p.parse_args()

    dd = hfds_factory(DATASET)
    helper = hfds_helper_factory(DATASET, features=dd[args.split].features)
    renderer = ExampleRenderer(features=helper.renderer_features)
    type_feat = helper.features["type"].feature
    fam_feat = helper.features["font"].feature
    text_name = helper.text_element_type_name
    id2idx = {x: i for i, x in enumerate(dd[args.split]["id"])}

    only = None
    if args.only_ids:
        only = {x.strip() for x in open(args.only_ids) if x.strip()}
    data = json.load(open(args.json))
    stop = len(data) if args.stop <= 0 else min(args.stop, len(data))
    data = data[max(0, args.start):stop]

    n_hit = 0
    with open(args.out, "w") as fout:
        for entry in tqdm(data, desc=f"{args.split}[{args.start}:{stop}]"):
            did = entry["id"].split("__")[0]
            if (only is not None and did not in only) or did not in id2idx:
                continue
            W, H = canvas_size(entry["conversations"][0]["value"])
            if W is None:
                continue
            ex, cm = curated_example(entry, dd[args.split][id2idx[did]], helper, W, H,
                                     fam_feat, type_feat, text_name)
            ms = max(W, H)
            kinds = [type_feat.int2str(t) if isinstance(t, int) else t for t in ex["type"]]
            c2j = {c: j for j, c in cm.items()}

            for j, ci in sorted(cm.items()):
                if ci >= ex["length"] or kinds[ci] != text_name:
                    continue
                if not (ex["text"][ci] or "").strip():
                    continue
                iso = flip_delta(subset(ex, [ci]), 0, helper, renderer, ms)
                total = iso > THR
                tot = int(total.sum())
                if tot == 0:
                    continue
                ys, xs = np.where(total)
                ink = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
                cands = []
                for k in range(ci + 1, ex["length"]):
                    if kinds[k] == text_name:
                        continue
                    x0, y0, x1, y1 = drawn_aabb(ex, k, W, H)
                    if x1 <= ink[0] or x0 >= ink[2] or y1 <= ink[1] or y0 >= ink[3]:
                        continue
                    cands.append(k)
                if not cands:
                    continue

                keep = sorted([ci] + cands)
                d = flip_delta(subset(ex, keep), keep.index(ci), helper, renderer, ms)
                hh, ww = min(d.shape[0], total.shape[0]), min(d.shape[1], total.shape[1])
                d, m, i0 = d[:hh, :ww], total[:hh, :ww], iso[:hh, :ww]
                denom = max(1, int(m.sum()))
                alive = (d > THR) & m
                hidden = 1.0 - int(alive.sum()) / denom
                dimmed = float((alive & (d < 0.5 * np.maximum(i0, 1))).sum()) / denom
                if hidden < args.min_hidden and dimmed < args.min_hidden:
                    continue

                by = []                                  # which of the candidates does it
                for k in cands:
                    kp = sorted([ci, k])
                    dk = flip_delta(subset(ex, kp), kp.index(ci), helper, renderer, ms)[:hh, :ww]
                    hk = 1.0 - int(((dk > THR) & m).sum()) / denom
                    if hk >= 0.01:
                        by.append({"crello": k, "elem": c2j.get(k), "type": kinds[k],
                                   "hidden": round(hk, 4)})
                by.sort(key=lambda r: -r["hidden"])
                fout.write(json.dumps({
                    "split": args.split, "id": did, "elem": j, "crello": ci,
                    "text": ex["text"][ci], "ink_px": tot, "ink_bbox": list(ink),
                    "hidden": round(hidden, 4), "dimmed": round(dimmed, 4), "occluders": by,
                }, ensure_ascii=False) + "\n")
                fout.flush()
                n_hit += 1
    print(f"wrote {args.out}: {n_hit} occluded text elements")


if __name__ == "__main__":
    main()

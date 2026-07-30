"""Re-render the final composition (`layer_4.png`) from the curated json, with wrap-to-fit.

Only `layer_4.png` is produced -- the element thumbnails (`ele_*.png`) are unchanged and stay in the
original `crello_images` tree.

The render is driven by the JSON, not by crello: for every text element the geometry (left/top/
width/height), font and font size come from the curated annotation, so the image shows exactly what
the annotation describes. Non-text elements keep crello's rasters, and its geometry unless the annotation moved
them.

Wrap-to-fit is forced on (`OPENCOLE_WRAP_TEXT=1` is set in-process if absent) because the curated
boxes were measured under it -- rendering without it would put the text on different lines.

Usage:
    source setup_env.sh curation
    python dataset/src/crello/render_revised_images.py \
        --json dataset/dataset/json/train_curated_final.json --split train \
        --out /data/jaeho/layout/crello_images_revised
"""
import argparse
import io
import json
import os
import re

os.environ.setdefault("OPENCOLE_WRAP_TEXT", "1")     # must be set before the renderer is imported

from PIL import Image                                                    # noqa: E402
from tqdm import tqdm                                                    # noqa: E402

from layoutlib.hfds import hfds_factory, hfds_helper_factory             # noqa: E402
from opencole.renderer.renderer import ExampleRenderer, WRAP_TEXT        # noqa: E402

DATASET = "crello"
_ELE_IMG = re.compile(r"ele_(\d+)\.png")
ELEMENT_RE = re.compile(r'\{[^{}]*?"index"[^{}]*?\}')
CANVAS_RE = re.compile(r"canvas width (\d+)px, canvas height (\d+)px")
_CANVAS_W = re.compile(r"width:?\s*(\d+)\s*px", re.IGNORECASE)
_CANVAS_H = re.compile(r"height:?\s*(\d+)\s*px", re.IGNORECASE)


def crello_index_map(entry):
    return {i: int(m.group(1)) for i, p in enumerate(entry.get("render_image", []))
            if (m := _ELE_IMG.search(p))}


def canvas_size(first_human):
    m = CANVAS_RE.search(first_human)
    if m:
        return int(m.group(1)), int(m.group(2))
    w, h = _CANVAS_W.search(first_human), _CANVAS_H.search(first_human)
    return (int(w.group(1)), int(h.group(1))) if w and h else None


def gpt_elements(entry):
    out = {}
    for turn in entry["conversations"]:
        if turn["from"] != "gpt":
            continue
        for m in ELEMENT_RE.findall(turn["value"]):
            try:
                o = json.loads(m)
            except Exception:
                continue
            if "index" in o:
                out[o["index"]] = o
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--json", required=True)
    p.add_argument("--split", required=True, choices=["train", "test", "validation"])
    p.add_argument("--out", required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=0)
    p.add_argument("--overwrite", action="store_true", help="re-render designs that already exist")
    p.add_argument("--only-ids", help="file of design ids, one per line: render only these")
    args = p.parse_args()

    only = None
    if args.only_ids:
        only = {x.strip() for x in open(args.only_ids) if x.strip()}

    if not WRAP_TEXT:
        raise SystemExit("OPENCOLE_WRAP_TEXT is off -- the curated boxes assume wrap-to-fit")

    dd = hfds_factory(DATASET)
    helper = hfds_helper_factory(DATASET, features=dd[args.split].features)
    renderer = ExampleRenderer(features=helper.renderer_features)
    type_feat = helper.features["type"].feature
    fam_feat = helper.features["font"].feature
    text_name = helper.text_element_type_name
    id2idx = {x: i for i, x in enumerate(dd[args.split]["id"])}

    data = json.load(open(args.json))
    stop = len(data) if args.stop <= 0 else min(args.stop, len(data))
    data = data[max(0, args.start):stop]
    os.makedirs(args.out, exist_ok=True)

    n_done = n_skip = n_miss = n_reordered = n_moved = 0
    for entry in tqdm(data, desc=f"{args.split}[{args.start}:{stop}]"):
        did = entry["id"].split("__")[0]
        if only is not None and did not in only:
            continue
        dest = os.path.join(args.out, did, "layer_4.png")
        if not args.overwrite and os.path.exists(dest):
            n_skip += 1
            continue
        if did not in id2idx:
            n_miss += 1
            continue
        ex = dd[args.split][id2idx[did]]
        cs = canvas_size(entry["conversations"][0]["value"])
        if cs is None:
            n_miss += 1
            continue
        W, H = cs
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
                # The reviewer can move a non-text element too (an image covering a headline). Take
                # the annotation only where it actually disagrees with crello: an unmoved element
                # matches crello's rounded geometry exactly, so leaving it on crello's float values
                # keeps every unedited render bit-for-bit what it was.
                o = gp.get(i)
                if o and ("left" in o and "top" in o) and (
                        o["left"] != round(ex["left"][ci] * W) or o["top"] != round(ex["top"][ci] * H)):
                    left[ci] = o["left"] / W
                    top[ci] = o["top"] / H
                    n_moved += 1
                continue
            if i < len(rt):
                text[ci] = rt[i]
            o = gp.get(i)
            if not o:
                continue
            left[ci] = o["left"] / W                       # the annotation drives the render
            top[ci] = o["top"] / H
            width[ci] = o["width"] / W
            height[ci] = o["height"] / H
            if o.get("font"):
                try:
                    font[ci] = fam_feat.str2int(o["font"])
                except Exception:
                    pass
            if o.get("font_size"):
                size[ci] = float(o["font_size"])
        exr = dict(ex)
        exr.update(text=text, left=left, top=top, width=width, height=height,
                   font=font, font_size=size)

        # The annotation now states the stacking explicitly in `order` (the reviewer can restack an
        # element that a later image was hiding). The renderer draws by list position, so honour it
        # by permuting the example -- `ele_*.png` file names are untouched, only the draw order is.
        n = exr["length"]
        seq = [None] * n
        for i, ci in cm.items():
            o = gp.get(i) or {}
            if o.get("order") is None or not (0 <= o["order"] < n) or ci >= n:
                seq = None
                break
            if seq[o["order"]] is not None:
                seq = None
                break
            seq[o["order"]] = ci
        if seq is not None and None not in seq and seq != list(range(n)):
            exr = {k: ([v[j] for j in seq] if isinstance(v, list) and len(v) == n else v)
                   for k, v in exr.items()}
            n_reordered += 1

        img = renderer.render(example=helper.convert_for_renderer(exr), max_size=max(W, H))
        os.makedirs(os.path.join(args.out, did), exist_ok=True)
        Image.open(io.BytesIO(img)).save(dest)
        n_done += 1

    print(f"rendered {n_done}, skipped {n_skip} (already present), missing {n_miss}, "
          f"restacked {n_reordered}, moved images {n_moved} -> {args.out}")


if __name__ == "__main__":
    main()

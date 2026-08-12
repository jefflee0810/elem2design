"""Put the original pixel boxes back into the predictor data, replacing the `pos_N` tokens.

The tokens are a 224-bin quantisation of each canvas axis, so they cannot be inverted: a bin is
~0.45% of the canvas, and anything off-canvas was clamped to the [0, 223] range on the way in.
Round-tripping `pos_N` back to pixels is off by a median of 1px but by as much as **9272px** on the
clamped ones. So the pixels are read from `{split}_curated_final.json`, which is where the tokens
came from, rather than recomputed.

The join is exact: `predictor_train.json` ids carry a `__group_order_multiturn` suffix, and once it
is stripped the two files hold the same 18157 designs in the same order, every element index
resolves, and every non-coordinate field already agrees.

Only `left`, `top`, `width` and `height` change, in place, so the key order of the source file is
preserved -- run this on either the original or the reordered variant and you get the matching
pixel version. The prompts need no edit: they never mention the token format, the model learns it
from the answers alone.

Usage:
    python dataset/src/crello/depos_predictor_boxes.py \
        --in      /home/cvlab19/project/junhwan/POSTERGEN/data/train/predictor_train.json \
        --curated dataset/dataset/json/train_curated_final.json \
        --out     /home/cvlab19/project/junhwan/POSTERGEN/data/train/predictor_train_pixel.json
"""
import argparse
import json
import os
import re

OBJ = re.compile(r"\{[^{}]*\}")
COORDS = ("left", "top", "width", "height")
DUMP = dict(ensure_ascii=False, separators=(",", ":"))


def _elements(entry):
    """index -> element object, across every gpt turn of one design."""
    out = {}
    for turn in entry.get("conversations", []):
        if turn.get("from") != "gpt":
            continue
        for m in OBJ.findall(turn["value"]):
            try:
                o = json.loads(m)
            except ValueError:
                continue
            if isinstance(o, dict) and "index" in o:
                out[o["index"]] = o
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--curated", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--indent", type=int, default=4)
    args = ap.parse_args()

    if os.path.exists(args.dst) and not args.force:
        raise SystemExit(f"{args.dst} exists; pass --force to overwrite")

    with open(args.src) as fh:
        data = json.load(fh)
    with open(args.curated) as fh:
        curated = json.load(fh)

    # (design, index) -> the pixel box the tokens were made from
    boxes = {}
    for entry in curated:
        for idx, obj in _elements(entry).items():
            boxes[(entry["id"], idx)] = {k: obj[k] for k in COORDS if k in obj}

    stats = dict(elements=0, replaced=0, unchanged=0, missing=0, turns=0)
    err = []

    for entry in data:
        did = entry["id"].split("__")[0]

        def sub(m, did=did):
            raw = m.group(0)
            try:
                obj = json.loads(raw)
            except ValueError:
                return raw
            if not isinstance(obj, dict) or "index" not in obj:
                return raw
            if json.dumps(obj, **DUMP) != raw:
                raise SystemExit(f"serialization mismatch:\n  {raw}")
            stats["elements"] += 1
            px = boxes.get((did, obj["index"]))
            if px is None:
                stats["missing"] += 1
                return raw
            changed = False
            for k in COORDS:
                if k not in obj or k not in px:
                    continue
                old = obj[k]
                if isinstance(old, str) and old.startswith("pos_"):
                    err.append(abs(int(old[4:]) - px[k]))  # only for reporting scale
                if old != px[k]:
                    changed = True
                obj[k] = px[k]
            stats["replaced" if changed else "unchanged"] += 1
            return json.dumps(obj, **DUMP)

        for turn in entry.get("conversations", []):
            if turn.get("from") != "gpt":
                continue
            stats["turns"] += 1
            turn["value"] = OBJ.sub(sub, turn["value"])

    tmp = args.dst + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=args.indent or None)
    os.replace(tmp, args.dst)

    print(f"designs   {len(data)}")
    print(f"gpt turns {stats['turns']}")
    print(f"elements  {stats['elements']}  (교체 {stats['replaced']}, 이미 동일 {stats['unchanged']})")
    print(f"curated 에서 못 찾은 element: {stats['missing']}")
    print(f"-> {args.dst}  ({os.path.getsize(args.dst)/1e6:.0f} MB)")


if __name__ == "__main__":
    main()

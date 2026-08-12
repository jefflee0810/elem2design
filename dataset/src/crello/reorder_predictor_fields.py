"""Reorder the keys of every predicted element so `font_size` is decided last among the fit fields.

The predictor generates one JSON object per element, autoregressively, so a key can only condition
on the keys before it. Today `font_size` is emitted 9th and `font` 12th, which asks the model for a
point size before it has chosen a typeface -- and at a fixed box height the GT font size differs by
**2.6x** across fonts (Bebas Neue 50 vs Cantarell 19, n=4244). The size is unanswerable at the point
it is asked.

`capitalize`, `letter_spacing` and `line_height` change the fitted size for the same reason and are
not rare (38% of elements set a non-zero letter spacing, 29% a non-unit line height), so they move
ahead of `font_size` too. The resulting order asks one well-posed question at a time:

    index, left, top, width, height            where does the block go
    font, capitalize, letter_spacing, line_height   what do the glyphs look like
    font_size                                  what size fits that box in that style
    angle, text_align, color                   the rest, which do not affect fit
    order                                      z-rank, conditioned on everything

Only values move; nothing is added, dropped or rewritten, and only the gpt turns are touched (the
human turns carry the planner's group JSON, which is not an element). Keys not in the list are kept
in their original relative order at the end, so an unexpected field survives instead of vanishing.

Usage:
    python dataset/src/crello/reorder_predictor_fields.py \
        --in  /home/cvlab19/project/junhwan/POSTERGEN/data/train/predictor_train.json \
        --out /home/cvlab19/project/junhwan/POSTERGEN/data/train/predictor_train_reordered.json
"""
import argparse
import json
import os
import re

FIELD_ORDER = (
    "index", "left", "top", "width", "height",
    "font", "capitalize", "letter_spacing", "line_height",
    "font_size",
    "angle", "text_align", "color",
    "order",
)

OBJ = re.compile(r"\{[^{}]*\}")
# The file is written with compact separators; re-serializing has to match byte for byte or the
# rewrite would silently reformat 200MB of unrelated text.
DUMP = dict(ensure_ascii=False, separators=(",", ":"))


def reorder(obj: dict) -> dict:
    known = [k for k in FIELD_ORDER if k in obj]
    rest = [k for k in obj if k not in FIELD_ORDER]  # keep anything unexpected, at the end
    return {k: obj[k] for k in known + rest}


def rewrite(value: str, stats: dict) -> str:
    """Rewrite every element object inside one gpt turn, leaving the surrounding text alone."""
    def sub(m):
        raw = m.group(0)
        try:
            obj = json.loads(raw)
        except ValueError:
            stats["unparsed"] += 1
            return raw
        if not isinstance(obj, dict) or "index" not in obj:
            stats["skipped"] += 1
            return raw
        if json.dumps(obj, **DUMP) != raw:
            # our serializer does not reproduce the file's formatting -- refuse rather than reflow
            raise SystemExit(f"serialization mismatch:\n  file: {raw}\n  ours: "
                             f"{json.dumps(obj, **DUMP)}")
        stats["elements"] += 1
        out = reorder(obj)
        if list(out) != list(obj):
            stats["reordered"] += 1
        return json.dumps(out, **DUMP)

    return OBJ.sub(sub, value)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    ap.add_argument("--force", action="store_true", help="allow overwriting an existing --out")
    # the source is written with indent=4; matching it keeps the diff to the key order alone
    ap.add_argument("--indent", type=int, default=4)
    args = ap.parse_args()

    if os.path.exists(args.dst) and not args.force:
        raise SystemExit(f"{args.dst} exists; pass --force to overwrite")

    with open(args.src) as fh:
        data = json.load(fh)

    stats = dict(elements=0, reordered=0, skipped=0, unparsed=0, turns=0)
    for entry in data:
        for turn in entry.get("conversations", []):
            if turn.get("from") != "gpt":
                continue
            stats["turns"] += 1
            turn["value"] = rewrite(turn["value"], stats)

    tmp = args.dst + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=args.indent or None)
    os.replace(tmp, args.dst)

    print(f"designs   {len(data)}")
    print(f"gpt turns {stats['turns']}")
    print(f"elements  {stats['elements']}  (재정렬됨 {stats['reordered']})")
    print(f"건드리지 않음: index 없는 객체 {stats['skipped']}, 파싱 실패 {stats['unparsed']}")
    print(f"-> {args.dst}  ({os.path.getsize(args.dst)/1e6:.0f} MB)")


if __name__ == "__main__":
    main()

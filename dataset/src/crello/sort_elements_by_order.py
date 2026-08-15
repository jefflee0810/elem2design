"""Emit each group's elements bottom-up: sorted by `order`, so the first prediction is the one
drawn first.

The predictor writes a group's elements one object at a time, and until now they came out in index
order -- an ordering that says nothing about the design. Sorting by `order` instead means the model
places the element that sits at the back before the ones that sit on top of it, which is how the
canvas is actually built, and it lets each later element condition on the ones already beneath it.

Only the *sequence* changes. Objects keep their own field order and values, and the text between
them (the `#####` / `$$$$$` separators and any `{}` for an empty group) is left exactly where it
was: the k-th object slot in a turn simply receives the k-th element in the new sequence.

`order` here is group-local (0..n-1 within the turn), which is what `predictor_train_IG_order*.json`
carries. On a file whose `order` is design-global the sort is still well defined -- the values are
just larger -- but check that is what you want before running it.

Usage:
    python dataset/src/crello/sort_elements_by_order.py \
        --in  .../predictor_train_IG_order_pixel.json \
        --out .../predictor_train_IG_order_pixel_sorted.json
"""
import argparse
import json
import os
import re

OBJ = re.compile(r"\{[^{}]*\}")
DUMP = dict(ensure_ascii=False, separators=(",", ":"))


def rewrite(value, stats):
    """Reorder the element objects inside one gpt turn, leaving every other character alone."""
    spans, objs = [], []
    for m in OBJ.finditer(value):
        try:
            o = json.loads(m.group(0))
        except ValueError:
            continue
        if not isinstance(o, dict) or "index" not in o:
            continue
        if json.dumps(o, **DUMP) != m.group(0):
            raise SystemExit(f"serialization mismatch:\n  {m.group(0)}")
        spans.append(m.span())
        objs.append(o)

    if len(objs) < 2:
        stats["single"] += len(objs)
        return value

    if any("order" not in o for o in objs):
        stats["no_order"] += sum(1 for o in objs if "order" not in o)
        return value

    stats["turns"] += 1
    stats["elements"] += len(objs)
    ordered = sorted(objs, key=lambda o: o["order"])
    if ordered != objs:
        stats["changed"] += 1
    if len({o["order"] for o in objs}) != len(objs):
        stats["dup_order"] += 1

    out, prev = [], 0
    for (a, b), o in zip(spans, ordered):
        out.append(value[prev:a])
        out.append(json.dumps(o, **DUMP))
        prev = b
    out.append(value[prev:])
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--indent", type=int, default=4)
    args = ap.parse_args()

    if os.path.exists(args.dst) and not args.force:
        raise SystemExit(f"{args.dst} exists; pass --force to overwrite")

    with open(args.src) as fh:
        data = json.load(fh)

    stats = dict(turns=0, elements=0, changed=0, single=0, no_order=0, dup_order=0)
    for entry in data:
        for turn in entry.get("conversations", []):
            if turn.get("from") == "gpt":
                turn["value"] = rewrite(turn["value"], stats)

    tmp = args.dst + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=args.indent or None)
    os.replace(tmp, args.dst)

    print(f"designs             {len(data)}")
    print(f"multi-element turns {stats['turns']}  (sequence changed {stats['changed']})")
    print(f"elements resorted   {stats['elements']}")
    print(f"single-element turns left alone {stats['single']}")
    if stats["no_order"]:
        print(f"WARNING objects without `order`: {stats['no_order']}")
    if stats["dup_order"]:
        print(f"WARNING turns with duplicate `order`: {stats['dup_order']}")
    print(f"-> {args.dst}  ({os.path.getsize(args.dst)/1e6:.0f} MB)")


if __name__ == "__main__":
    main()

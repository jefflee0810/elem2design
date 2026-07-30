"""Apply the reviewer's edits from serve_curation_editor.py into the multi-turn json.

Handles the edits that change the DATA (text, font/size, stacking order). Position edits on TEXT
elements (dx/dy) are NOT written here on purpose: they change where the glyphs land, so they belong
to the ink measurement -- pass the same edits file to `build_final_boxes.py --edits`, and the
re-measured boxes already carry the move. Writing them in both places would double-count. A non-text
element has no ink pass (its box IS its rect), so its dx/dy is applied here.

    curation_edits.jsonl   {"split","id","elem","text"?,"font"?,"font_size"?,"dx"?,"dy"?,"order"?}
      -> render_text[elem]                       (text)
      -> the gpt turn's "font" / "font_size"     (font, font_size)
      -> the gpt turn's "left" / "top"           (dx/dy, non-text elements only)
      -> the gpt turn's "order", on every element (stacking; `ele_*.png` names are untouched)
      -> human-turn text mentions                (text, so the prompt matches what is rendered)

Then:
    compute_ink_pass.py --json <out> --edits curation_edits.jsonl   -> new tight bboxes
    finalize_curated_json.py --json <out> --ink <new ink pass>      -> final json

Usage:
    python dataset/src/crello/apply_curation_edits.py \
        --edits dataset/dataset/curation/curation_edits.jsonl \
        --json-dir dataset/dataset/json --in-suffix _clipfixed --out-suffix _edited
"""
import argparse
import json
import os
import re
from collections import Counter, defaultdict

ELEMENT_RE = re.compile(r'\{[^{}]*?"index"[^{}]*?\}')
_ELE_IMG = re.compile(r"ele_(\d+)\.png")
ORDER_PROMPT = ("Also predict each element's global stacking order as an integer 'order' field "
                "(0 = rendered first).")


def crello_index_map(entry):
    return {i: int(m.group(1)) for i, p in enumerate(entry.get("render_image", []))
            if (m := _ELE_IMG.search(p))}


def resolve_order(n, targets):
    """Draw order as a list of original indices after moving `targets` ({index: position}).

    Must match serve_curation_editor.resolve_order: stacking is a permutation, so moving one element
    pushes the others aside (remove-and-reinsert), and edits are applied in index order so the result
    does not depend on which one the reviewer made first.
    """
    seq = list(range(n))
    for ci in sorted(targets):
        if ci in seq:
            seq.remove(ci)
            seq.insert(max(0, min(len(seq), targets[ci])), ci)
    return seq


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--edits", required=True)
    p.add_argument("--json-dir", default="dataset/dataset/json")
    p.add_argument("--in-suffix", default="_clipfixed")
    p.add_argument("--out-suffix", default="_edited")
    p.add_argument("--splits", default="train,test")
    args = p.parse_args()

    by_split = defaultdict(dict)
    if os.path.exists(args.edits):
        for line in open(args.edits):
            line = line.strip()
            if line:
                r = json.loads(line)
                by_split[r["split"]][(r["id"], int(r["elem"]))] = r
    print(f"edits: { {k: len(v) for k, v in by_split.items()} }")

    for split in args.splits.split(","):
        path = os.path.join(args.json_dir, f"{split}{args.in_suffix}.json")
        if not os.path.exists(path):
            print(f"skip {split}: {path} not found")
            continue
        edits = by_split.get(split, {})
        data = json.load(open(path))
        stats = Counter()
        for entry in data:
            did = entry["id"].split("__")[0]
            rt = entry.get("render_text", [])
            changed_text = []
            for i in range(len(rt)):
                r = edits.get((did, i))
                if r and r.get("text") is not None and r["text"] != rt[i]:
                    changed_text.append((rt[i], r["text"]))
                    rt[i] = r["text"]
                    stats["text"] += 1
            if changed_text:                       # keep the prompt in sync with what is rendered
                changed_text.sort(key=lambda x: -len(x[0]))
                for turn in entry["conversations"]:
                    if turn["from"] != "human":
                        continue
                    v = turn["value"]
                    for old, new in changed_text:
                        if old:
                            v = v.replace('"' + old + '"', '"' + new + '"')
                    turn["value"] = v

            # `order` is the crello index, i.e. the number in `ele_<n>.png`, and it is written for
            # EVERY element (not just edited ones) so the annotation states the stacking explicitly.
            # The file names are left alone -- only the field moves.
            cm = crello_index_map(entry)
            pos = {}
            if cm and sorted(cm.values()) == list(range(len(cm))):
                targets = {}
                for i, ci in cm.items():
                    r = edits.get((did, i))
                    if r and r.get("order") is not None:
                        targets[ci] = int(r["order"])
                        stats["order"] += 1
                seq = resolve_order(len(cm), targets)
                rank = {ci: p for p, ci in enumerate(seq)}
                pos = {i: rank[ci] for i, ci in cm.items()}
            else:
                stats["order_skipped"] += 1

            def sub(m):
                o = json.loads(m.group(0))
                idx = o.get("index")
                hit = False
                if idx in pos and o.get("order") != pos[idx]:
                    # rebuild so `order` sits right after `index`, as in *_single_turn_order.json
                    rest = {k: v for k, v in o.items() if k not in ("index", "order")}
                    o = {"index": idx, "order": pos[idx], **rest}
                    hit = True
                r = edits.get((did, idx))
                if r and "font" not in o and (r.get("dx") or r.get("dy")):
                    # Non-text elements are the one case where dx/dy is written here. For text it is
                    # deliberately left to the ink measurement in build_final_boxes.py, but an image
                    # has no ink pass -- its box IS its rect, so the move is just a shift.
                    o["left"] = round(o.get("left", 0) + float(r.get("dx") or 0))
                    o["top"] = round(o.get("top", 0) + float(r.get("dy") or 0))
                    stats["moved_image"] += 1
                    hit = True
                if r and "font" in o:              # font/size edits are text elements only
                    if r.get("font") and r["font"] != o.get("font"):
                        o["font"] = r["font"]
                        stats["font"] += 1
                        hit = True
                    if r.get("font_size") and float(r["font_size"]) != float(o.get("font_size", 0)):
                        fs = float(r["font_size"])
                        o["font_size"] = int(fs) if fs == int(fs) else fs
                        stats["font_size"] += 1
                        hit = True
                return json.dumps(o, ensure_ascii=False) if hit else m.group(0)

            for turn in entry["conversations"]:
                if turn["from"] == "gpt":
                    turn["value"] = ELEMENT_RE.sub(sub, turn["value"])
            if pos:                                # the prompt must ask for what the answer states
                for turn in entry["conversations"]:
                    if turn["from"] != "human" or ORDER_PROMPT in turn["value"]:
                        continue
                    # `order` is asked for once, with the global instruction -- that is the first
                    # paragraph. In the multi-turn json a per-category prompt ("Now predict the
                    # background elements: ...") follows a blank line, and tacking it onto that
                    # would read as if it applied to that category alone.
                    head, sep, tail = turn["value"].partition("\n\n")
                    turn["value"] = head.rstrip() + " " + ORDER_PROMPT + sep + tail
                    break

        out = os.path.join(args.json_dir, f"{split}{args.out_suffix}.json")
        with open(out, "w") as f:
            json.dump(data, f, ensure_ascii=False, indent=4)
        moved = sum(1 for r in edits.values() if r.get("dx") or r.get("dy"))
        print(f"wrote {out}  ({len(data)} entries)")
        print(f"  text={stats['text']}  font={stats['font']}  font_size={stats['font_size']}"
              f"  order={stats['order']} (skipped {stats['order_skipped']} designs)"
              f"  moved_image={stats['moved_image']}"
              f"  | dx/dy on {moved} elements -> pass --edits to compute_ink_pass.py")


if __name__ == "__main__":
    main()

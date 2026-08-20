"""Reorder each answer's elements to follow the order its layout_instruction names them.

WHY

The plan reads "layer the large pink 'Life' text (element 9) at the top, followed by ..." and the
answer then lists elements 2,3,4,6,7,9,11 -- ascending by `order`, which is a z-rank and has
nothing to do with the sentence the model just read. Emitting them in the order the instruction
introduces them lines the two up, so the model writes the elements in the order it was told about
them.

WHAT IS AND IS NOT TOUCHED

Only the sequence of element objects in the assistant turns. Each object keeps its own fields
verbatim, `order` included -- that is a z-rank, independent of the sequence, and the renderer sorts
by it either way. The human turns are left completely alone: their `[ALL SUPPLIED ELEMENTS]` and
`Now predict ...` lists are what the `<image>` slots align against, so reordering them would hand
the model the wrong picture for every image element.

UNMENTIONED ELEMENTS

24 of 80,604 turns leave one element unnamed. Those go last, ascending among themselves.
"""
import json
import os
import re
import sys
from collections import Counter

SRC = ("/home/cvlab19/project/junhwan/POSTERGEN/data/train/"
       "predictor_train_IG_order_pixel_sorted_h.json")
DST = ("/home/cvlab19/project/junhwan/POSTERGEN/data/train/"
       "predictor_train_IG_order_pixel_planorder_h.json")

GROUP = re.compile(r"current group:\s*(\{.*?\n\})", re.DOTALL)
# "element 3", "elements 3, 4, and 5", "elements 6, 7, 8" -- a run of numbers after the word
RUN = re.compile(r"\belements?\b((?:\s*(?:,|and|&|/)?\s*\d+)+)", re.IGNORECASE)
NUM = re.compile(r"\d+")
OBJ = re.compile(r"\{[^{}]*\}")


def mention_order(instr: str) -> list[int]:
    out = []
    for m in RUN.finditer(instr or ""):
        for x in NUM.findall(m.group(1)):
            i = int(x)
            if i not in out:
                out.append(i)
    return out


def target_order(group_ids: list[int], instr: str) -> list[int]:
    """Group ids, in the order the instruction names them; anything unnamed last, ascending."""
    named = [x for x in mention_order(instr) if x in group_ids]
    return named + sorted(x for x in group_ids if x not in named)


def main():
    data = json.load(open(SRC))
    stats = Counter()
    unmentioned_turns = []

    for entry in data:
        conv = entry["conversations"]
        for i in range(0, len(conv), 2):
            if conv[i]["from"] != "human" or i + 1 >= len(conv):
                continue
            m = GROUP.search(conv[i]["value"])
            if not m:
                stats["turn_without_group_block"] += 1
                continue
            plan = json.loads(m.group(1))
            ids = plan.get("elements") or []
            instr = plan.get("layout_instruction") or ""
            stats["turns"] += 1

            answer = conv[i + 1]["value"]
            objs = OBJ.findall(answer)
            parsed = []
            ok = True
            for o in objs:
                try:
                    parsed.append((json.loads(o), o))
                except Exception:
                    ok = False
                    break
            if not ok or not parsed:
                stats["answer_unparsed"] += 1
                continue

            by_index = {}
            for obj, raw in parsed:
                idx = obj.get("index")
                if not isinstance(idx, int) or idx in by_index:
                    ok = False
                    break
                by_index[idx] = raw
            if not ok:
                stats["answer_odd_indices"] += 1
                continue

            want = target_order(ids, instr)
            # only elements the answer actually contains, then anything the answer has spare
            seq = [x for x in want if x in by_index]
            seq += [x for x in by_index if x not in seq]
            if len(seq) != len(by_index):
                stats["answer_mismatch"] += 1
                continue

            named = [x for x in mention_order(instr) if x in ids]
            if len(named) < len(ids):
                stats["turns_with_unmentioned"] += 1
                if len(unmentioned_turns) < 30:
                    unmentioned_turns.append((entry["id"], ids, named))

            current = [obj["index"] for obj, _raw in parsed]
            if seq == current:
                stats["unchanged"] += 1
                continue
            stats["reordered"] += 1
            conv[i + 1]["value"] = " ".join(by_index[x] for x in seq)

    with open(DST, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=4)

    print(f"wrote {DST}  ({os.path.getsize(DST)/1e6:.1f} MB)")
    for k in sorted(stats):
        print(f"  {k:26s} {stats[k]}")
    if unmentioned_turns:
        print(f"\nturns whose instruction left an element unnamed (first {len(unmentioned_turns)}):")
        for did, ids, named in unmentioned_turns[:8]:
            print(f"  {did}  group {ids}  named {named}")


if __name__ == "__main__":
    sys.exit(main())

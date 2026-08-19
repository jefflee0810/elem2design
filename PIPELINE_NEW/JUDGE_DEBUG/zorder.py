"""Global z-order for the judge, group-local order for the predictor.

WHY TWO NUMBERINGS

The predictor writes `order` as a rank WITHIN its group, restarting at 0 every turn. That is what
the checkpoint was trained on and what the predictor must keep being shown. It is also useless to
the judge: `order: 0` on a title says nothing about whether the title is above or below the photo
placed two turns ago, and diagnosing "hidden by another element" is exactly what the judge is asked
to do. So the judge sees design-global ranks and edits those, and the result is translated back.

READING IS EXACT, WRITING IS NOT

group -> global loses nothing: a global rank is just the position of an element in the sequence
group mode already draws, so (turn, group rank) determines it uniquely. That is the direction the
prompt uses, and it is always safe.

global -> group is the lossy one, and only matters for the numbers, never for the picture.
`reorder_elements_by_order` sorts inside each turn chunk and stacks the chunks in turn order, so a
turn's elements occupy a CONTIGUOUS band of global z and bands never interleave -- a rank within a
group cannot say "draw this before an element from an earlier turn". Measured on
qwen3_vl_pixle_intra_group_H_fix_wrap_retrieve_1st (298 turns, 822 elements): an element reaches on
average 16.3% of its design's z positions without leaving its band, and 38% of turns hold a single
element, whose group rank is always 0.

So the picture is always drawn from the global ranks in GLOBAL mode, which honours any move -- and
with nothing edited it renders identically to group mode (checked pixel for pixel on 60
candidates), so it is a generalisation rather than a special case. `group_order` exists only for
the predictor, which was trained to read and write ranks within a group, and `unreachable` names
the elements whose group rank cannot encode the move that the render nonetheless shows.
"""
from __future__ import annotations

import json
import os
import re

OBJ = re.compile(r"\{[^{}]*\}")


def elements_of(text: str) -> list[dict]:
    out = []
    for m in OBJ.finditer(text or ""):
        try:
            o = json.loads(m.group(0))
        except Exception:
            continue
        if isinstance(o.get("index"), int):
            out.append(o)
    return out


def previous_bands(case) -> list[tuple[str, list[dict]]]:
    """(turn name, elements) for each turn committed before this one, oldest first.

    Read per turn rather than from the joined text because the turn boundary IS the band boundary.
    """
    ddir = os.path.join(case.run, case.dirname)
    turns = sorted(t for t in os.listdir(ddir) if t.startswith("turn_"))
    out = []
    for t in turns[: case.turn_index]:
        p = os.path.join(ddir, t, "accepted.txt")
        if os.path.exists(p):
            out.append((t, elements_of(open(p, encoding="utf-8").read())))
    return out


def bands_for(case, candidate_text: str) -> list[list[dict]]:
    """Every band of the design as it would stand if this turn produced `candidate_text`."""
    return [els for _, els in previous_bands(case)] + [elements_of(candidate_text)]


# --------------------------------------------------------------------------- the two numberings

def sequence(bands: list[list[dict]]) -> list[tuple[int, int]]:
    """(band, element index) in global z order -- what group mode actually draws."""
    seq = []
    for b, els in enumerate(bands):
        for e in sorted(els, key=lambda x: _order(x)):
            seq.append((b, e["index"]))
    return seq


def _order(e: dict) -> int:
    o = e.get("order")
    return o if isinstance(o, int) else 0


def global_map(bands: list[list[dict]]) -> dict[int, int]:
    """{element index: design-global z rank}."""
    return {i: rank for rank, (_b, i) in enumerate(sequence(bands))}


def group_map(seq: list[tuple[int, int]]) -> dict[int, int]:
    """{element index: rank within its own band}, taken from a global sequence."""
    seen: dict[int, int] = {}
    out = {}
    for b, i in seq:
        out[i] = seen.get(b, 0)
        seen[b] = seen.get(b, 0) + 1
    return out


def renumber(text: str, mapping: dict[int, int]) -> str:
    """The same elements with `order` replaced. Elements the mapping omits are left alone."""
    def sub(m):
        try:
            o = json.loads(m.group(0))
        except Exception:
            return m.group(0)
        i = o.get("index")
        if not isinstance(i, int) or i not in mapping:
            return m.group(0)
        o["order"] = mapping[i]
        return json.dumps(o, ensure_ascii=False)

    return OBJ.sub(sub, text or "")


# --------------------------------------------------------------------------- editing

def move(seq: list[tuple[int, int]], targets: dict[int, int]) -> list[tuple[int, int]]:
    """Put each named element at its requested global rank; everyone else keeps relative order.

    This is a move, not a swap: pulling an element out and re-inserting is what makes the rest of
    the design shift by one instead of trading places with whatever sat at the target.
    """
    entry = {i: (b, i) for b, i in seq}
    rest = [x for x in seq if x[1] not in targets]
    for i in sorted(targets, key=lambda k: targets[k]):
        if i not in entry:
            continue
        pos = max(0, min(int(targets[i]), len(rest)))
        rest.insert(pos, entry[i])
    return rest


def rebuild(bands: list[list[dict]], gmap: dict[int, int]) -> list[tuple[int, int]]:
    """The sequence group mode would actually draw given these group-local ranks."""
    out = []
    for b, els in enumerate(bands):
        for e in sorted(els, key=lambda x: gmap.get(x["index"], _order(x))):
            out.append((b, e["index"]))
    return out


def apply(bands: list[list[dict]], targets: dict[int, int]) -> dict:
    """Move elements in global z and report both numberings.

    Returns `global_order` (what the judge asked for), `group_order` (what the predictor gets), and
    `unreachable` -- elements whose requested position group-local numbering cannot reproduce,
    because it lies outside their turn's band.
    """
    before = sequence(bands)
    after = move(before, targets)
    gmap = group_map(after)

    # Round trip: rebuild the draw order from the group-local ranks alone. Anything the bands
    # cannot express comes back different, and the edit would silently do nothing rather than fail.
    asked = {i: r for r, (_b, i) in enumerate(after)}
    got = {i: r for r, (_b, i) in enumerate(rebuild(bands, gmap))}
    unreachable = {i: {"asked": asked[i], "got": got[i]}
                   for i in targets if i in asked and asked[i] != got.get(i)}
    return {
        "global_order": asked,
        "group_order": gmap,
        "global_order_before": {i: r for r, (_b, i) in enumerate(before)},
        # only the elements the judge actually asked to move -- the ones displaced by a move are
        # supposed to shift, and listing them would bury the real problem
        "unreachable": unreachable,
        # true when the picture the predictor gets is the picture the judge asked for
        "group_matches_global": [i for _b, i in after] == [i for _b, i in rebuild(bands, gmap)],
        "moved": sorted(targets),
    }


# --------------------------------------------------------------------------- prompt-side views

def global_maps(case, candidate_text: str) -> tuple[dict[int, int], dict[int, int]]:
    """(previous elements, this candidate's elements) -> design-global rank.

    The candidate is always the LAST band, so the earlier turns' global ranks do not depend on
    which candidate is being shown -- one numbering serves the whole prompt.
    """
    prev = [els for _, els in previous_bands(case)]
    prev_map = global_map(prev)
    offset = sum(len(b) for b in prev)
    cand = sorted(elements_of(candidate_text), key=_order)
    return prev_map, {e["index"]: offset + r for r, e in enumerate(cand)}


def globalise(case, text: str, *, band: str) -> str:
    """`text` with `order` rewritten to design-global ranks.

    `band="previous"` for the committed turns, `band="current"` for one candidate or this turn's
    accepted text. Anything not in that band is left alone.
    """
    prev_map, cand_map = global_maps(case, text if band == "current" else "")
    return renumber(text, cand_map if band == "current" else prev_map)


def is_group_run(run: str) -> bool:
    """True when this run's `order` is group-local and so needs translating for the judge.

    A run recorded as global already speaks the judge's numbering; converting it again would
    renumber correct values into wrong ones.
    """
    import json as _json

    try:
        with open(os.path.join(run, "run_config.json"), encoding="utf-8") as fh:
            return (_json.load(fh).get("order_mode") or "global") == "group"
    except Exception:
        return False

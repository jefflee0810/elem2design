"""What the judge is allowed to return, and what happens to the canvas when it does.

The pipeline's judge only picks an index. This lets it also hand back corrections, so a prompt can
be tried in three increasingly interventionist modes without changing any calling code:

    {"choice": 0, "reason": "..."}                          pick one           (pipeline parity)
    {"choice": 0, "reason": "...", "edits": [...]}          pick, then fix     the element numbers
    {"choice": 0, "reason": "...", "plan": {...}}           pick, then rewrite the plan

`edits` are PARTIAL: an entry needs `index` plus whichever fields it wants to change, and every
other field of that element is kept. That matters because a judge asked to restate a whole element
tends to drop `font`/`color`/`order`, and a text element missing an attribute is silently discarded
by the renderer's schema.

Rendering an edit re-uses the run's own committed history: the turns before this one are replayed
from their `accepted.txt`, so the only thing that differs from the original picture is this turn.
"""
from __future__ import annotations

import copy
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.parsing import _balanced_json  # noqa: E402

OBJ = re.compile(r"\{[^{}]*\}")
EDITABLE = {"left", "top", "width", "height", "font_size", "angle", "text_align",
            "letter_spacing", "line_height", "capitalize", "font", "color", "order"}


# --------------------------------------------------------------------------- parsing

def _normalise_edit(e: dict) -> dict | None:
    """One edit, whichever spelling the prompt asked for.

    Two shapes are in use. The short one names the field directly:

        {"index": 16, "top": 62}

    The later prompts use one property per entry, and call the element `element_id`:

        {"element_id": 16, "property": "color", "value": [255, 255, 255], "reason": "..."}

    Both collapse to the first shape, which is what `apply_edits` merges.
    """
    if not isinstance(e, dict):
        return None
    idx = e.get("index", e.get("element_id"))
    if not isinstance(idx, int):
        return None
    if "property" in e:
        prop = str(e["property"])
        if prop not in EDITABLE or "value" not in e:
            return None
        return {"index": idx, prop: e["value"]}
    out = {k: v for k, v in e.items() if k in EDITABLE}
    return {"index": idx, **out} if out else None


def parse_response(raw: str, n_candidates: int) -> dict:
    """(choice, reason, edits, plan, action, mode). Never raises -- a bad reply is a datapoint."""
    text = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.DOTALL).strip()
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    out = {"choice": None, "reason": "", "edits": [], "plan": None, "mode": "unparsed",
           "action": None, "retry_reason": "", "reinforced_plan": None,
           "layout_instruction": "", "raw": raw}

    obj = _balanced_json(text)
    if isinstance(obj, dict):
        out["mode"] = "json"
        out["reason"] = str(obj.get("reason") or "")
        c = obj.get("choice")
        try:
            c = int(c)
            # the prompt numbers from 0; exactly n is the one value that can only be 1-based
            out["choice"] = c if 0 <= c < n_candidates else (n_candidates - 1 if c == n_candidates
                                                             else None)
        except (TypeError, ValueError):
            out["choice"] = None

        # accept / edit / retry_with_feedback -- prompts 05 and 06
        act = obj.get("action")
        if isinstance(act, str):
            out["action"] = act.strip()
        out["retry_reason"] = str(obj.get("retry_reason") or "")
        # 06 returns only the rewritten instruction -- group_id/role/elements/rationale are
        # unchanged, so making the model repeat them is tokens for nothing. An older reply that
        # still sends the whole `reinforced_plan` is accepted too.
        rp = obj.get("reinforced_plan")
        if isinstance(rp, dict):
            out["reinforced_plan"] = rp
        li = obj.get("layout_instruction")
        if isinstance(li, str) and li.strip():
            out["layout_instruction"] = li.strip()

        edits = obj.get("edits")
        if isinstance(edits, list):
            out["edits"] = [x for x in (_normalise_edit(e) for e in edits) if x]
        plan = obj.get("plan")
        if isinstance(plan, dict):
            out["plan"] = plan
        # `retry_with_feedback` asks for a rerun, not a patch -- never apply edits under it
        if out["action"] == "retry_with_feedback":
            out["edits"] = []
    else:
        m = re.search(r'"choice"\s*:\s*(\d+)', text)
        if m:
            c = int(m.group(1))
            out["choice"] = c if 0 <= c < n_candidates else None
            out["mode"] = "regex"

    if out["choice"] is None:
        out["choice"] = 0
        out["mode"] = "fallback" if out["mode"] == "unparsed" else out["mode"] + "_no_choice"
    return out


# --------------------------------------------------------------------------- applying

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


def split_order_edits(edits: list[dict]) -> tuple[list[dict], dict[int, int]]:
    """(edits to merge as fields, {element: requested global z}).

    `order` is pulled out because it is not a per-element field like the others: moving one element
    in z renumbers every element after it, and the prompt lets the judge move elements placed in
    earlier turns as well. `zorder` does that; `apply_edits` handles the rest.
    """
    fields, moves = [], {}
    for e in edits:
        rest = {k: v for k, v in e.items() if k != "order"}
        if isinstance(e.get("order"), int):
            moves[e["index"]] = e["order"]
        if len(rest) > 1:            # more than just `index`
            fields.append(rest)
    return fields, moves


def apply_edits(candidate_text: str, edits: list[dict], *, allowed=EDITABLE) -> tuple[str, list]:
    """Merge partial edits into the candidate's elements. Returns (new text, applied log).

    Only fields in `allowed` are taken, and only for indices the candidate already has -- a judge
    is correcting this group's placement, not inventing elements or renaming text. `order` is the
    exception and is handled by `zorder` instead; see `split_order_edits`.
    """
    els = elements_of(candidate_text)
    by_index = {e["index"]: e for e in els}
    applied = []
    for edit in edits:
        i = edit.get("index")
        if i not in by_index:
            applied.append({"index": i, "skipped": "not in this candidate"})
            continue
        changed = {}
        for k, v in edit.items():
            if k == "index" or k not in allowed:
                continue
            old = by_index[i].get(k)
            if old != v:
                by_index[i][k] = v
                changed[k] = [old, v]
        applied.append({"index": i, "changed": changed})
    # keep the original ordering of the elements
    return " ".join(json.dumps(e, ensure_ascii=False) for e in els), applied


def apply_plan_patch(plan: dict, patch: dict | None) -> dict:
    if not patch:
        return plan
    out = copy.deepcopy(plan)
    for k, v in patch.items():
        out[k] = v
    return out


# --------------------------------------------------------------------------- rendering

_RECORDS: dict[tuple[str, str], object] = {}


def _record(case):
    key = (case.meta.get("split") or "test", case.design_id)
    if key not in _RECORDS:
        from common import design_data

        recs = design_data.load_records(key[0], [key[1]])
        _RECORDS[key] = recs.get(key[1])
    return _RECORDS[key]


def accumulated_before(case) -> str:
    """The run's own committed output for every turn before this one."""
    from common.render_util import chunk

    ddir = os.path.join(case.run, case.dirname)
    turns = sorted(t for t in os.listdir(ddir) if t.startswith("turn_"))
    acc = ""
    for t in turns[: case.turn_index]:
        p = os.path.join(ddir, t, "accepted.txt")
        if os.path.exists(p):
            acc += chunk(open(p, encoding="utf-8").read())
    return acc


def render_chunks(case, chunks: list[str], out_path: str, *,
                  order_mode: str | None = None) -> str | None:
    """Render an explicit list of per-turn outputs. None on failure.

    `render` replays the run's own earlier turns; this takes them as arguments, which is what a
    global re-render needs -- moving an element in global z renumbers elements in earlier turns
    too, so those chunks are not the ones on disk any more.
    """
    from common.render_util import chunk, render_prediction

    rec = _record(case)
    if rec is None:
        return None
    img = render_prediction("".join(chunk(c) for c in chunks), rec, order_mode=order_mode)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    img.save(out_path)
    return out_path


def previous_chunks(case) -> list[str]:
    """The run's committed output for each turn before this one, one string per turn."""
    ddir = os.path.join(case.run, case.dirname)
    turns = sorted(t for t in os.listdir(ddir) if t.startswith("turn_"))
    out = []
    for t in turns[: case.turn_index]:
        p = os.path.join(ddir, t, "accepted.txt")
        if os.path.exists(p):
            out.append(open(p, encoding="utf-8").read())
    return out


def render(case, turn_text: str, out_path: str, *, order_mode: str | None = None) -> str | None:
    """Render the design as it would look if this turn produced `turn_text`. None on failure."""
    from common.render_util import chunk, render_prediction

    rec = _record(case)
    if rec is None:
        return None
    img = render_prediction(accumulated_before(case) + chunk(turn_text), rec,
                            order_mode=order_mode)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    img.save(out_path)
    return out_path


def run_order_mode(run: str) -> str | None:
    """Whatever the run itself used, so a re-render stacks its layers the same way."""
    try:
        with open(os.path.join(run, "run_config.json"), encoding="utf-8") as fh:
            return json.load(fh).get("order_mode")
    except Exception:
        return None

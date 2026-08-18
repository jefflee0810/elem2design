"""Parsing and repair for both models' outputs.

Neither model is constrained to valid output at inference, and a turn that fails to parse would stall
the loop forever. Everything here degrades instead of raising: the planner path always ends up with
at least one unassigned element to place, and the predictor path always ends up with a (possibly
empty) list of well-formed elements. The repairs that fired are returned so they land in the run log
rather than disappearing.
"""
from __future__ import annotations

import json
import re

from .prompt_render import ROLES

_OBJ = re.compile(r"\{.*?\}", re.DOTALL)
_POS = re.compile(r"^pos_(\d+)$")
_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.MULTILINE)

NUM_POS_BINS = 224

# Attributes the crello element schema needs on a text element. If any is absent the parser drops
# the element silently at render time, so a partial text prediction would just vanish.
TEXT_ATTRS = (
    "color", "angle", "font_size", "text_align", "line_height",
    "font", "capitalize", "letter_spacing",
)
TEXT_DEFAULTS = {
    "color": [0, 0, 0], "angle": 0, "font_size": 32, "text_align": "left",
    "line_height": 1.0, "font": "Montserrat", "capitalize": "false", "letter_spacing": 0.0,
}


def _balanced_json(text: str):
    """First balanced {...} in `text`, decoded. Tolerates prose or fences around it."""
    text = _FENCE.sub("", text)
    depth = start = 0
    in_str = esc = False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start : i + 1])
                except json.JSONDecodeError:
                    return None
    return None


# --------------------------------------------------------------------------- planner


def parse_turn_plan(raw: str, *, remaining, used_group_ids, turn: int):
    """(plan | None, repairs). None means the caller should retry or force a group."""
    repairs: list[str] = []
    obj = _balanced_json(raw or "")
    if obj is None:
        return None, ["unparseable"]
    plan = obj.get("turn_plan", obj)
    if not isinstance(plan, dict):
        return None, ["turn_plan not an object"]

    elements = plan.get("elements")
    if not isinstance(elements, list):
        return None, ["elements missing"]
    remaining_set = set(remaining)
    kept, seen = [], set()
    for e in elements:
        try:
            e = int(e)
        except (TypeError, ValueError):
            continue
        if e in seen:
            repairs.append(f"dup {e}")
            continue
        if e not in remaining_set:
            repairs.append(f"not-remaining {e}")
            continue
        seen.add(e)
        kept.append(e)
    if not kept:
        return None, repairs + ["no valid elements"]
    if kept != sorted(kept):
        repairs.append("resorted")
    kept.sort()

    role = plan.get("role")
    if role not in ROLES:
        match = next((r for r in ROLES if isinstance(role, str) and r.split("/")[0] in role), None)
        role = match or ("background block" if turn == 0 else "content block")
        repairs.append(f"role->{role}")

    gid = plan.get("group_id")
    if not isinstance(gid, int) or gid < 0 or gid in used_group_ids:
        gid = (max(used_group_ids) + 1) if used_group_ids else 0
        repairs.append(f"group_id->{gid}")

    rationale = plan.get("rationale")
    if not isinstance(rationale, dict):
        rationale = {}
    for k in ("why_this_group", "why_now", "why_this_layout"):
        rationale.setdefault(k, "")

    instruction = plan.get("layout_instruction")
    if not isinstance(instruction, str) or not instruction.strip():
        instruction = f"Place the elements of this {role} sensibly on the canvas."
        repairs.append("layout_instruction synthesized")

    return {
        "group_id": gid,
        "role": role,
        "elements": kept,
        "rationale": rationale,
        "layout_instruction": instruction,
    }, repairs


def forced_plan(remaining, used_group_ids, record, turn: int) -> dict:
    """Last resort so the loop always makes progress. Takes exactly one element."""
    e = min(remaining)
    if turn == 0:
        role = "background block"
    else:
        role = "content block" if not record.is_image(e) else "decorative block"
    return {
        "group_id": (max(used_group_ids) + 1) if used_group_ids else 0,
        "role": role,
        "elements": [e],
        "rationale": {
            "why_this_group": "Fallback: the planner produced no usable group.",
            "why_now": "Remaining elements must still be placed.",
            "why_this_layout": "No planner guidance was available.",
        },
        "layout_instruction": f"Place element {e} in a reasonable position on the canvas.",
    }


# --------------------------------------------------------------------------- predictor


class Candidate:
    __slots__ = ("elements", "line", "coverage", "dropped", "clamped", "filled")

    def __init__(self, elements, dropped, clamped):
        self.elements = elements
        self.dropped = dropped
        self.clamped = clamped
        self.filled: list[int] = []
        self.coverage = 0.0
        self.line = ""

    def rebuild(self):
        self.line = " ".join(
            json.dumps(e, ensure_ascii=False, separators=(",", ":")) for e in self.elements
        )
        return self.line

    def meta(self):
        return {
            "coverage": round(self.coverage, 3),
            "n_elements": len(self.elements),
            "dropped": self.dropped,
            "clamped": self.clamped,
            "filled": self.filled,
        }


def _clamp_pos(value, clamped, key):
    """Normalise one geometry field to either a valid `pos_N` token or a plain number.

    The model occasionally emits a bare quoted number (`"height":"394"`) instead of a token.
    `unmap_pos_tokens` only rewrites `pos_N`, so such a value reaches the renderer as a STRING and
    skia raises deep inside `render()` -- which is caught and turns the whole canvas blank. Coercing
    it to an int here keeps it as a raw pixel value, which is what the renderer does with any
    non-discretised coordinate anyway.
    """
    if isinstance(value, str):
        m = _POS.match(value)
        if m:
            n = int(m.group(1))
            if not 0 <= n <= NUM_POS_BINS - 1:
                clamped.append(key)
                return f"pos_{max(0, min(NUM_POS_BINS - 1, n))}"
            return value
        try:
            clamped.append(f"{key}:str->num")
            return int(float(value))
        except (TypeError, ValueError):
            clamped.append(f"{key}:unparseable")
            return "pos_0"
    if isinstance(value, (int, float)):
        return value
    clamped.append(f"{key}:bad-type")
    return "pos_0"


def sanitize_prediction(raw: str, target_ids, record, gt_attrs=None) -> Candidate:
    """Keep only well-formed elements of this group, in the order the model emitted them."""
    target = list(target_ids)
    target_set = set(target)
    dropped, clamped, seen, out = [], [], set(), []
    for chunk in _OBJ.findall(raw or ""):
        try:
            d = json.loads(chunk)
        except json.JSONDecodeError:
            continue
        idx = d.get("index")
        if not isinstance(idx, int):
            continue
        if idx not in target_set:
            dropped.append(idx)
            continue
        if idx in seen:
            continue
        seen.add(idx)
        for k in ("left", "top", "width", "height"):
            if k not in d:
                clamped.append(f"{idx}.{k}:missing")
                d[k] = "pos_0" if k in ("left", "top") else "pos_56"
            d[k] = _clamp_pos(d[k], clamped, f"{idx}.{k}")
        if not record.is_image(idx):
            for a in TEXT_ATTRS:
                if a not in d or d[a] is None:
                    d[a] = (gt_attrs or {}).get(idx, {}).get(a, TEXT_DEFAULTS[a])
        out.append(d)
    cand = Candidate(out, dropped, clamped)
    cand.coverage = len(seen) / max(1, len(target))
    cand.rebuild()
    return cand


def fill_missing(cand: Candidate, target_ids, record, gt_attrs=None, next_order: int = 1000):
    """Synthesize a centred box for any element of the group nobody placed.

    Losing an element outright is worse than placing it badly -- it would silently disappear from
    the design and from any metric computed on it.
    """
    have = {e["index"] for e in cand.elements}
    for idx in target_ids:
        if idx in have:
            continue
        d = {
            "index": idx,
            "left": "pos_84", "top": "pos_84", "width": "pos_56", "height": "pos_56",
            "order": next_order,
        }
        next_order += 1
        if not record.is_image(idx):
            for a in TEXT_ATTRS:
                d[a] = (gt_attrs or {}).get(idx, {}).get(a, TEXT_DEFAULTS[a])
        cand.elements.append(d)
        cand.filled.append(idx)
    cand.rebuild()
    return cand


def parse_judge_pick(raw: str, ids, *, prompt: str = "", default=None):
    """(candidate id, info) for a judge asked to answer with one of `ids`.

    The prompt labels candidates by their real index, so the reply is used as-is when it names one
    of them -- no position-to-index translation. Never raises: the judge must not be able to stall
    the loop, so an unusable reply falls back to the first id and says so in `mode`.
    """
    ids = list(ids)
    allowed = set(ids)
    fallback = ids[0] if default is None else default
    text = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.DOTALL).strip()

    def coerce(k):
        if k in allowed:
            return k
        # a model that ignored "numbered from 0" and answered 1-based; only meaningful when the
        # ids are the usual contiguous run
        if ids == list(range(len(ids))) and k == len(ids):
            return ids[-1]
        return None

    obj = _balanced_json(text)
    if isinstance(obj, dict) and "choice" in obj:
        try:
            k = coerce(int(obj["choice"]))
            if k is not None:
                return k, {"mode": "json", "prompt": prompt, "raw": raw}
        except (TypeError, ValueError):
            pass
    m = re.search(r'"choice"\s*:\s*(\d+)', text)
    if m:
        k = coerce(int(m.group(1)))
        if k is not None:
            return k, {"mode": "regex", "prompt": prompt, "raw": raw}
    for m in re.finditer(r"\b(\d+)\b", text):
        k = coerce(int(m.group(1)))
        if k is not None:
            return k, {"mode": "loose", "prompt": prompt, "raw": raw}
    return fallback, {"mode": "fallback", "prompt": prompt, "raw": raw}


def parse_judge_choice(raw: str, n: int, default: int = 0):
    """(index0, mode). Never raises -- the judge must not be able to stall the loop.

    The prompt numbers candidates from 0, so `choice` is used as-is. A value of exactly `n` is read
    as a 1-based answer from a model that ignored the instruction: that is the only number which
    cannot be a valid 0-based index, so the reading is unambiguous.
    """
    text = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.DOTALL).strip()

    def coerce(k):
        if 0 <= k < n:
            return k
        return n - 1 if k == n else None

    obj = _balanced_json(text)
    if isinstance(obj, dict) and "choice" in obj:
        try:
            k = coerce(int(obj["choice"]))
            if k is not None:
                return k, "json"
        except (TypeError, ValueError):
            pass
    m = re.search(r'"choice"\s*:\s*(\d+)', text)
    if m:
        k = coerce(int(m.group(1)))
        if k is not None:
            return k, "regex"
    for m in re.finditer(r"\b(\d+)\b", text):
        k = coerce(int(m.group(1)))
        if k is not None:
            return k, "loose"
    return default, "fallback"

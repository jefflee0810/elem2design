"""Prompt templates and the element-line formats the two trained models expect.

Every format here is reproduced from the SFT data rather than invented, and `smoke.py --stage prompt`
asserts that regenerating a real sample's turns from these functions matches the training json
byte-for-byte. The formats are easy to get subtly wrong and a mismatch is silent: the model still
answers, just from a distribution it was never trained on.

The three that bite:

  * planner and predictor use DIFFERENT element-line syntax (JSONL vs `element N: kind=...`)
  * the planner's first turn carries an `<image>` slot per image element, its continuation turns do
    NOT -- they say the asset was "supplied in the first turn" and carry only the canvas image
  * substitution is longest-name-first `str.replace`, not `string.Template`, so `$canvas_width` is
    consumed before `$canvas` could swallow its prefix
"""
from __future__ import annotations

import json
import os

IMAGE_SLOT = "<image>"

PROMPT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "prompts")

PLANNER_FIRST = "planning_agent_w_retrieve_multiturn_first.txt"
PLANNER_CONTINUE = "planning_agent_w_retrieve_multiturn_continue.txt"
PREDICTOR_FIRST = "predict_agent_multiturn_first.txt"
PREDICTOR_CONTINUE = "predict_agent_multiturn_continue.txt"
JUDGE = "judge_group_choice.txt"

ROLES = (
    "background block",
    "visual/hero block",
    "title/headline block",
    "content block",
    "support block",
    "decorative block",
)

_CACHE: dict[str, str] = {}


def load_prompt(name: str) -> str:
    if name not in _CACHE:
        with open(os.path.join(PROMPT_DIR, name), encoding="utf-8") as fh:
            _CACHE[name] = fh.read()
    return _CACHE[name]


def prompt_sha256(name: str) -> str:
    import hashlib

    return hashlib.sha256(load_prompt(name).encode("utf-8")).hexdigest()


def render_template(template: str, values: dict[str, str]) -> str:
    """`$name` substitution, longest name first (POSTERGEN's prompt_renderer semantics).

    Deliberately not `string.Template`: the templates contain `$` inside no other construct, and
    longest-first ordering is what makes overlapping names like `$canvas` / `$canvas_width` safe.
    """
    rendered = template
    for name in sorted(values, key=len, reverse=True):
        rendered = rendered.replace(f"${name}", values[name])
    return rendered


def image_slots(n: int) -> str:
    return "\n".join([IMAGE_SLOT] * n)


# --------------------------------------------------------------------------- element lines


def planner_element_lines(indices, texts, *, first_turn: bool) -> str:
    """JSONL inventory for the planner.

    first turn:  {"element_id":0,"type":"image","source_asset":"image slot"} <image>
                 {"element_id":2,"type":"text","text":"GO"}
    continuation:{"element_id":0,"type":"image","source_asset":"supplied in the first turn"}
                 {"element_id":2,"type":"text","text":"GO"}

    Only the first turn carries image slots -- the continuation prompt's single `<image>` is the
    canvas, so emitting slots here would desync every subsequent turn's image list.
    """
    asset = "image slot" if first_turn else "supplied in the first turn"
    lines = []
    for i in indices:
        text = texts[i]
        if text == "":
            obj = {"element_id": i, "type": "image", "source_asset": asset}
            line = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
            if first_turn:
                line += f" {IMAGE_SLOT}"
        else:
            obj = {"element_id": i, "type": "text", "text": text}
            line = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
        lines.append(line)
    return "\n".join(lines)


def predictor_element_lines(indices, texts) -> str:
    """`element 0: kind=image, asset=<image>` / `element 2: kind=text, text="GO"`.

    The text is json-dumped, so a newline inside it becomes the two characters `\\n` -- matching the
    training data, where the inventory is single-line per element.
    """
    lines = []
    for i in indices:
        text = texts[i]
        if text == "":
            lines.append(f"element {i}: kind=image, asset={IMAGE_SLOT}")
        else:
            lines.append(f"element {i}: kind=text, text={json.dumps(text, ensure_ascii=False)}")
    return "\n".join(lines)


def group_context(turn_plan: dict) -> str:
    """`$current_group` -- the whole plan object, indented, as the predictor saw it in training."""
    return json.dumps(turn_plan, ensure_ascii=False, indent=2)


# --------------------------------------------------------------------------- turn builders


def planner_first_turn(record, *, element_images: bool = True) -> tuple[str, list[str]]:
    """(user_text, image_paths) for planner turn 0.

    Image order is positional, not named: the inventory sits above `[REFERENCE DESIGNS]` in the
    template, so element assets must precede the references in the list.
    """
    text = render_template(
        load_prompt(PLANNER_FIRST),
        {
            "title": record.title,
            "intention": record.intention,
            "canvas_width": str(record.canvas_width),
            "canvas_height": str(record.canvas_height),
            "element_lines": planner_element_lines(
                record.element_ids, record.render_text, first_turn=element_images
            ),
            "retrieved_examples": image_slots(len(record.reference_paths)),
        },
    )
    images = []
    if element_images:
        images += [record.asset_path(i) for i in record.image_element_ids]
    images += list(record.reference_paths)
    _check_slots(text, images, "planner turn 0")
    return text, images


def planner_continue_turn(record, remaining, canvas_path: str) -> tuple[str, list[str]]:
    text = render_template(
        load_prompt(PLANNER_CONTINUE),
        {
            "current_canvas_image": IMAGE_SLOT,
            "remaining_element_lines": planner_element_lines(
                remaining, record.render_text, first_turn=False
            ),
        },
    )
    images = [canvas_path]
    _check_slots(text, images, "planner continuation")
    return text, images


def predictor_first_turn(record, turn_plan: dict, target_ids) -> tuple[str, list[str]]:
    text = render_template(
        load_prompt(PREDICTOR_FIRST),
        {
            "canvas_width": str(record.canvas_width),
            "canvas_height": str(record.canvas_height),
            "all_element_lines": predictor_element_lines(record.element_ids, record.render_text),
            "retrieved_examples": image_slots(len(record.reference_paths)),
            "current_group": group_context(turn_plan),
            "target_group_elements": predictor_element_lines(target_ids, record.render_text),
        },
    )
    images = (
        [record.asset_path(i) for i in record.image_element_ids]
        + list(record.reference_paths)
        + [record.asset_path(i) for i in target_ids if record.is_image(i)]
    )
    _check_slots(text, images, "predictor turn 0")
    return text, images


def predictor_continue_turn(record, turn_plan: dict, target_ids, canvas_path: str):
    text = render_template(
        load_prompt(PREDICTOR_CONTINUE),
        {
            "current_canvas_state": IMAGE_SLOT,
            "current_group": group_context(turn_plan),
            "target_group_elements": predictor_element_lines(target_ids, record.render_text),
        },
    )
    images = [canvas_path] + [record.asset_path(i) for i in target_ids if record.is_image(i)]
    _check_slots(text, images, "predictor continuation")
    return text, images


def _check_slots(text: str, images: list, where: str) -> None:
    n = text.count(IMAGE_SLOT)
    if n != len(images):
        raise ValueError(f"{where}: {n} '{IMAGE_SLOT}' slots but {len(images)} images")

"""Rendering a prediction string to a canvas image (env `e2d` only).

Two things `crello.util.render` requires that are easy to miss:

  * the prediction is a STRING it regexes `{...}` out of, and draw order is order of appearance --
    the `order` field is dropped by the element schema. Since `order` is a design-wide z-rank and
    groups interleave in z, the whole accumulated string has to go through
    `reorder_elements_by_order_global` again on every turn, not just once at the end.
  * `render_image` / `render_text` are indexed by the element's `index` field, and a failed asset
    open falls back to the relative path "app/placeholder.png" -- so the process cwd must be the
    repo root.
"""
from __future__ import annotations

import os

from . import renderer_env  # noqa: F401  -- pins the renderer flags before opencole is imported

REPO_ROOT = "/home/cvlab19/project/jaeho/elem2design"

_render = None
_reorder = None


def _lazy():
    global _render, _reorder
    if _render is None:
        from crello.util import render, reorder_elements_by_order_global

        _render = render
        _reorder = reorder_elements_by_order_global
    return _render, _reorder


def chunk(turn_output: str) -> str:
    """Wrap one turn's raw output in the markers the reorder helpers split on."""
    return f" ##### {turn_output} $$$$$ "


def render_prediction(accumulated: str, record, *, element_root: str | None = None):
    """PIL image of the whole design so far. Never raises -- a blank canvas beats a dead run."""
    from PIL import Image

    render, reorder = _lazy()
    root = element_root or _element_root(record)
    try:
        ordered = reorder(accumulated)
    except Exception:
        ordered = accumulated
    try:
        cwd = os.getcwd()
        os.chdir(REPO_ROOT)  # for the "app/placeholder.png" fallback inside render()
        try:
            return render(
                ordered,
                root,
                record.render_image,
                record.render_text,
                record.canvas_width,
                record.canvas_height,
            )
        finally:
            os.chdir(cwd)
    except Exception as exc:
        print(f"[render] {record.design_id}: {exc}")
        return Image.new("RGB", (record.canvas_width, record.canvas_height), "white")


def _element_root(record) -> str:
    from . import design_data

    return design_data.ELEMENT_ROOT


def blank_canvas(record):
    from PIL import Image

    return Image.new("RGB", (record.canvas_width, record.canvas_height), "white")

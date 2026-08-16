"""Rendering a prediction string to a canvas image.

Two things `crello.util.render` requires that are easy to miss:

  * the prediction is a STRING it regexes `{...}` out of, and draw order is order of appearance --
    the `order` field is dropped by the element schema. So z-order has to be imposed by sorting the
    string before handing it over, and re-imposed on the whole accumulated string every turn rather
    than once at the end.
  * `render_image` / `render_text` are indexed by the element's `index` field, and a failed asset
    open falls back to the relative path "app/placeholder.png" -- so the process cwd must be the
    repo root.

What `order` MEANS depends on which predictor checkpoint is running, so the sort does too:

  GLOBAL  `order` is a design-wide z-rank. Groups interleave in z (measured: 36% of elements land
          below something already on the canvas), so every turn's elements have to be merged into
          one sequence and sorted together -- turn boundaries carry no z information.
          Checkpoint: PIPELINE_NEW_PIXEL (predictor_train_*_pixel.json).

  GROUP   `order` restarts at 0 within each group and ranks only that group's elements; z between
          groups is the turn sequence. So each turn's chunk is sorted on its own and the chunks are
          stacked in the order they were predicted. The training data emits each group already
          ascending (verified 80604/80604 turns, always exactly 0..n-1), which makes this a no-op
          on a well-behaved model -- it is applied anyway so a model slip cannot silently invert z.
          Checkpoint: trained on predictor_train_IG_order_pixel_sorted.json.

Picking the wrong one renders a plausible-looking canvas with the layers wrong, so the mode is
pinned once from argv (see `run_pipeline.py --order-mode`) rather than defaulted per call site.
"""
from __future__ import annotations

import os

from . import renderer_env  # noqa: F401  -- pins the renderer flags before opencole is imported

REPO_ROOT = "/home/cvlab19/project/jaeho/elem2design"

GLOBAL = "global"
GROUP = "group"
ORDER_MODES = (GLOBAL, GROUP)

_order_mode = GLOBAL
_render = None
_reorder: dict = {}


def set_order_mode(mode: str) -> str:
    """Pin how `order` is read for the rest of the process. Returns the mode, for logging."""
    global _order_mode
    if mode not in ORDER_MODES:
        raise ValueError(f"order mode must be one of {ORDER_MODES}, got {mode!r}")
    _order_mode = mode
    return mode


def order_mode() -> str:
    return _order_mode


def _lazy():
    global _render
    if _render is None:
        from crello.util import (render, reorder_elements_by_order,
                                 reorder_elements_by_order_global)

        _render = render
        _reorder[GLOBAL] = reorder_elements_by_order_global
        _reorder[GROUP] = reorder_elements_by_order
    return _render, _reorder


def chunk(turn_output: str) -> str:
    """Wrap one turn's raw output in the markers the reorder helpers split on."""
    return f" ##### {turn_output} $$$$$ "


def render_prediction(accumulated: str, record, *, element_root: str | None = None,
                      order_mode: str | None = None):
    """PIL image of the whole design so far. Never raises -- a blank canvas beats a dead run."""
    from PIL import Image

    render, reorder = _lazy()
    root = element_root or _element_root(record)
    try:
        ordered = reorder[order_mode or _order_mode](accumulated)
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

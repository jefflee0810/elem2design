"""Pin the renderer flags to the settings the training canvases were rendered with.

Import this BEFORE anything that imports `opencole` -- the flags are module constants read once at
import time, so setting them later has no effect.

The canvases the predictor saw during training were produced by
`DATA_GENERATION_PIPELINE/runs/train_curated_final/launch_full_train_qwen27b*.sh`, which sets:

    export OPENCOLE_WRAP_TEXT=1
    export OPENCOLE_EXTRA_FONTS=1
    unset  OPENCOLE_APPLY_OPACITY

so inference has to render the same way or the model is looking at a different picture than it was
trained on. `OPENCOLE_EXTRA_FONTS` is the easy one to miss: without it five font families fall back
to Montserrat and the text simply looks different.

`OPENCOLE_APPLY_OPACITY` stays off, matching the canvases above. It has no effect on a prediction
anyway: the model emits no opacity, so `convert_for_renderer` supplies 1.0 and the flag is a no-op
here. Turning it on only matters where a real opacity value exists -- rendering crello GT.

These are SET, not defaulted, on purpose. `setup_env.sh` exports the flags per profile, and the
profile a user happens to source (`original` sets neither of these the way we need) would otherwise
silently win. `values()` is logged into run_config.json so the run records what it actually used.
"""
from __future__ import annotations

import os

REQUIRED = {
    "OPENCOLE_WRAP_TEXT": "1",
    "OPENCOLE_EXTRA_FONTS": "1",
}
UNSET = ("OPENCOLE_APPLY_OPACITY",)


def pin(overrides: dict | None = None) -> dict:
    """Apply the flags and return {name: (before, after)} for logging.

    `overrides` maps a flag to the value it should take, or to None to unset it, and wins over the
    defaults above. Call it again with overrides before anything imports opencole -- the renderer
    reads these once at import and freezes them into module constants.
    """
    plan = {k: v for k, v in REQUIRED.items()}
    plan.update({k: None for k in UNSET})
    plan.update(overrides or {})

    changed = {}
    for k, v in plan.items():
        before = os.environ.get(k)
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
        changed[k] = (before, v)
    return changed


def values() -> dict:
    """What the renderer actually resolved to. Import-safe: returns {} if opencole is absent."""
    try:
        from opencole.renderer.fonts import EXTRA_FONT_MAP_ENABLED
        from opencole.renderer.renderer import APPLY_OPACITY, WRAP_TEXT

        return {
            "WRAP_TEXT": bool(WRAP_TEXT),
            "EXTRA_FONTS": bool(EXTRA_FONT_MAP_ENABLED),
            "APPLY_OPACITY": bool(APPLY_OPACITY),
        }
    except Exception:
        return {}


pin()

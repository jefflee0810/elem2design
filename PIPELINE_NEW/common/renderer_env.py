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

`OPENCOLE_APPLY_OPACITY` is now pinned ON by request, which is the one flag that does NOT match the
canvases above. Only 1.2% of crello elements have a non-unit opacity, so the two renderings differ
on few designs -- but they do differ, and the honest fix is to re-render the training canvases with
opacity on before trusting a checkpoint trained against them.

These are SET, not defaulted, on purpose. `setup_env.sh` exports the flags per profile, and the
profile a user happens to source (`original` sets neither of these the way we need) would otherwise
silently win. `values()` is logged into run_config.json so the run records what it actually used.
"""
from __future__ import annotations

import os

REQUIRED = {
    "OPENCOLE_WRAP_TEXT": "1",
    "OPENCOLE_EXTRA_FONTS": "1",
    "OPENCOLE_APPLY_OPACITY": "1",
}
UNSET = ()


def pin() -> dict:
    """Apply the flags and return {name: (before, after)} for logging."""
    changed = {}
    for k, v in REQUIRED.items():
        before = os.environ.get(k)
        os.environ[k] = v
        changed[k] = (before, v)
    for k in UNSET:
        before = os.environ.pop(k, None)
        changed[k] = (before, None)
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

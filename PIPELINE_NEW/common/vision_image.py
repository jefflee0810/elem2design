"""Preparing a picture so a vision server will actually accept it.

Qwen's image processor refuses an extreme sliver outright:

    ValueError: absolute aspect ratio must be smaller than 200, got 1274.0

and crello designs are full of them -- divider rules saved as `1274x1`, `239x1`, `548x5` PNGs. One
such element makes the whole request 400, which is not a slightly worse judgement but no judgement
at all: the pipeline logs `chosen=0(http_error)` and keeps the first candidate. It cost 6 of 403
turns in one ablation setting before anyone noticed, because a fallback looks like a decision.

Downscaling makes it worse, not better: 1274x6 (212:1) capped to a 768 long edge becomes 768x3,
which is 256:1. So the aspect fix has to come after the resize.

Padding rather than stretching: a hairline rule padded into a taller frame is still a hairline,
where a stretch to the same frame would show the judge a thick bar that is not in the design.
"""
from __future__ import annotations

import base64
import io
import math

# The processor's hard limit is 200. Half of it leaves room for whatever resizing happens
# server-side without landing back on the error.
ASPECT_LIMIT = 100


def fit_aspect(img, limit: int = ASPECT_LIMIT):
    """Letterbox `img` until neither side is more than `limit` times the other."""
    from PIL import Image

    w, h = img.size
    if not w or not h or max(w, h) <= limit * min(w, h):
        return img
    size = (w, math.ceil(w / limit)) if w > h else (math.ceil(h / limit), h)
    canvas = Image.new(img.mode, size, "white")
    canvas.paste(img, ((size[0] - w) // 2, (size[1] - h) // 2))
    return canvas


def data_url(path: str, max_side: int = 768) -> str:
    """A PNG data URL the vision server will accept, downscaled and un-slivered."""
    from PIL import Image

    img = Image.open(path).convert("RGB")
    if max(img.size) > max_side:
        s = max_side / max(img.size)
        img = img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))))
    img = fit_aspect(img)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

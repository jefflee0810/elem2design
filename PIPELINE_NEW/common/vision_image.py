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

The other half of this is alpha. Crello element assets are RGBA and mostly transparent. A plain
`.convert("RGB")` drops the alpha channel and keeps whatever RGB sat underneath -- measured across
the run, that is pure black in 9619 of 9621 sampled pixels, so the judge was being shown black
silhouettes.

WHAT TO PUT BEHIND THE ARTWORK

The planner and predictor have no choice: they were trained through `qwen_vl_utils.to_rgb`, which
composites onto WHITE, so that is what they must keep receiving. `to_rgb` here reproduces it
exactly, for those paths and for anything comparing against them.

The judge is prompted zero-shot and has no such constraint, and white costs it real information:
52 of 181 transparent assets are at least 70% white artwork, several of them 100% white over 95%
transparency, and on a white ground those elements are simply not there. The judge cannot tell a
missing element from a white logo. So it gets a checkerboard instead -- the convention every image
tool uses for transparency, which keeps both white and dark artwork legible. See CHECKER for why
the mid-tone board rather than the light one. The cells are sized from the source so that after the
downscale they land near 32px, well above the 16px patch, rather than aliasing into flat grey.
"""
from __future__ import annotations

import base64
import io
import math

# The processor's hard limit is 200. Half of it leaves room for whatever resizing happens
# server-side without landing back on the error.
ASPECT_LIMIT = 100

# GIMP's default "mid-tone checks". The light boards every other tool defaults to (#FFF+#CCC in
# Photoshop Light, Figma and most web CSS) are the wrong choice here: crello assets skew white --
# 75 of 168 transparent ones are near-white artwork against 15 near-black -- and white artwork on a
# white square has zero contrast. Measured worst-case contrast across those assets: #FFF+#CCC and a
# dimmed variant both land at a median of 20 with ~100 assets below the visibility threshold, this
# pair at 70 with 49, and it is the only option symmetric between the extremes (102 either way).
CHECKER = ((153, 153, 153), (102, 102, 102))
CHECKER_CELLS = 24          # across the long side, so a 768px render gets ~32px cells


def to_rgb(img):
    """Flatten onto white, exactly as `qwen_vl_utils.to_rgb` does for the other two models."""
    from PIL import Image

    if img.mode != "RGBA":
        return img.convert("RGB")
    white = Image.new("RGB", img.size, (255, 255, 255))
    white.paste(img, mask=img.split()[3])
    return white


def checkerboard(size, cells: int = CHECKER_CELLS):
    """A transparency checkerboard, `cells` squares across the long side."""
    from PIL import Image, ImageDraw

    w, h = size
    step = max(4, max(w, h) // max(1, cells))
    board = Image.new("RGB", size, CHECKER[0])
    d = ImageDraw.Draw(board)
    for y in range(0, h, step):
        for x in range(0, w, step):
            if (x // step + y // step) % 2:
                d.rectangle([x, y, x + step - 1, y + step - 1], fill=CHECKER[1])
    return board


def flatten(img, background: str = "checker"):
    """RGBA onto a visible ground. `background` is "white", "checker", or a PIL colour."""
    from PIL import Image

    if img.mode != "RGBA":
        return img.convert("RGB")
    if background == "white":
        return to_rgb(img)
    ground = (checkerboard(img.size) if background == "checker"
              else Image.new("RGB", img.size, background))
    ground.paste(img, mask=img.split()[3])
    return ground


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


def data_url(path: str, max_side: int = 768, background: str | None = None) -> str:
    """A PNG data URL the vision server will accept, downscaled and un-slivered.

    `background` overrides what goes behind transparent pixels; the default comes from
    $JUDGE_ALPHA_BG so a run can be repeated under either without a code change.
    """
    import os

    from PIL import Image

    background = background or os.environ.get("JUDGE_ALPHA_BG", "checker")
    img = flatten(Image.open(path), background)
    if max(img.size) > max_side:
        s = max_side / max(img.size)
        img = img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))))
    img = fit_aspect(img)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

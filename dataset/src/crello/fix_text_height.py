"""Grow text elements' `height` until the box covers the text the renderer actually draws.

The curated boxes are far too short: measured over 101 text elements, the stored height covered the
rendered ink in only 11% of cases, missing by up to 138px on large type. The cause is structural
rather than noisy -- `render_text` puts line i's em-box top at `i*font_size*line_height` below the
element's `top` and draws its baseline at that minus the font's ascent, so the ink runs from `top`
down to roughly `(n-1)*font_size*line_height + ascent + descent`, which nothing was setting height
from.

WHY THIS IS SAFE TO CHANGE
    `height` is not an input to text layout -- `opencole/renderer/text_utils.py` never reads it.
    Verified by rendering 40 designs before and after adding 40px to every unrotated text height:
    40/40 pixel-identical.

    The exception is rotation. `renderer.py` rotates about `(width/2, height/2)`, so for an element
    with `angle != 0` the height IS a position input; the same test changed 7/7 designs that contain
    rotated text. Those are left alone (`--rotated compensate` shifts left/top to cancel the pivot
    move instead, which is exact but edits coordinates the model predicts).

HOW THE INK IS MEASURED
    Not by rendering. `make_text_blob` lays each span out as `skia.Font(typeface, int(font_size))`
    with glyph positions from `getXPos` plus `letterSpacing`, so shifting `font.getBounds(glyphs)`
    by those same positions reproduces the ink rect directly. Checked against real renders of 523
    elements: p05..p95 of the bottom-edge error is within +-1px, worst underestimate 0.77px, and it
    runs 28x faster. `--margin` (default 2px) covers that plus antialiasing.

    The text is wrapped first, exactly as the renderer wraps it, or a box that forces three lines
    would be measured as one.

    Because the flags are read at import time, run this with the same renderer settings the data
    was rendered under: OPENCOLE_WRAP_TEXT=1 OPENCOLE_EXTRA_FONTS=1.

USAGE
    OPENCOLE_WRAP_TEXT=1 OPENCOLE_EXTRA_FONTS=1 python -m crello.fix_text_height \\
        --in  dataset/dataset/json/train_curated_final.json \\
        --out dataset/dataset/json/train_curated_final_h.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys

OBJ = re.compile(r"\{[^{}]*\}")


def set_field(obj_text: str, field: str, value):
    """Replace one field's value inside the object's own text, leaving every byte else alone.

    Re-dumping the parsed dict would work for the curated files but not for the predictor ones:
    those pack elements as {"index":0,"left":40,...} with no spaces, and json.dumps would respace
    every element it touched. Editing in place keeps whatever style the file already uses.
    """
    if isinstance(value, float) and value == int(value):
        value = int(value)
    out, n = re.subn(rf'("{field}"\s*:\s*)(-?\d+(?:\.\d+)?)',
                     lambda m: m.group(1) + repr(value), obj_text, count=1)
    return out if n else obj_text


def _ink():
    """Imported lazily so --help works without skia and the renderer flags."""
    import skia

    from opencole.renderer import text_utils
    from opencole.renderer.auto_line import wrap_to_box
    from opencole.renderer.schema import TextElement

    from crello.util import renderer as _R

    fm = _R.font_manager
    typefaces: dict = {}

    def typeface(font, weight, style):
        k = (font, weight, style)
        if k not in typefaces:
            typefaces[k] = skia.Typeface.MakeFromData(fm.lookup(font, weight, style))
        return typefaces[k]

    def ink_bottom(el, text):
        """Lowest drawn pixel, measured down from the element's own top. None if nothing is drawn."""
        if not text.strip():
            return None
        t = wrap_to_box(text, float(el["width"]), str(el["font"]), float(el["font_size"]),
                        float(el.get("letter_spacing") or 0.0),
                        str(el.get("capitalize", "false")).lower() == "true")
        # lines come from lineMap, not from the "\n" characters; built as renderer.py builds it
        lines, idx = [], 0
        for ch in t:
            if ch == "\n":
                idx += 1
            lines.append(idx)
        e = TextElement(
            uuid="", type="textElement", width=float(el["width"]), height=float(el["height"]),
            text=t, fontSize=float(el["font_size"]), font=str(el["font"]),
            lineHeight=float(el.get("line_height") or 1.0),
            textAlign=str(el.get("text_align") or "left"),
            capitalize=str(el.get("capitalize", "false")).lower() == "true",
            letterSpacing=float(el.get("letter_spacing") or 0.0), opacity=1.0,
            boldMap=text_utils.generate_map([False] * len(t)),
            italicMap=text_utils.generate_map([False] * len(t)),
            colorMap=text_utils.generate_map(["#000000"] * len(t)),
            lineMap=text_utils.generate_map(lines))
        bottom = None
        for li, line in enumerate(text_utils.make_text_spans(e)):
            y = li * e.fontSize * (e.lineHeight or 1.0)
            blobs = [text_utils.make_text_blob(e, s, fm) for s in line]
            for span, b in zip(line, blobs):
                s = span.text.upper() if e.capitalize else span.text
                s = s.strip("\n")
                if not s:
                    continue
                tf = typeface(e.font,
                              "bold" if span.style.bold else "regular",
                              "bolditalic" if span.style.bold and span.style.italic
                              else "bold" if span.style.bold
                              else "italic" if span.style.italic else "regular")
                font = skia.Font(tf, int(e.fontSize))
                glyphs = font.textToGlyphs(s)
                if not glyphs:
                    continue
                by = y - b.metrics.fAscent
                for g in font.getBounds(glyphs):
                    if not g.isEmpty():
                        bottom = by + g.bottom() if bottom is None else max(bottom, by + g.bottom())
        return bottom

    return ink_bottom


def rotate_fix(el, new_h, angle):
    """left/top that keep a rotated element where it was after its pivot moved to (w/2, new_h/2).

    renderer.py applies translate(left, top) then rotate(angle, w/2, h/2), so moving the pivot by
    d shifts every drawn point by R(d) - d; subtracting that from left/top cancels it exactly.
    """
    d = (new_h - float(el["height"])) / 2.0
    a = math.radians(float(angle))
    dx = -math.sin(a) * d          # R((0, d)) - (0, d), with R skia's rotation by `angle`
    dy = math.cos(a) * d - d
    # deliberately NOT rounded: every other coordinate in the file is an integer, but rounding these
    # gives up to half a pixel back and that was enough to change 5 of 60 rendered designs
    return el["left"] + dx, el["top"] + dy


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    ap.add_argument("--margin", type=int, default=2,
                    help="px added below the measured ink (default 2: method error + antialiasing)")
    ap.add_argument("--shrink", action="store_true",
                    help="also pull oversized boxes in; by default heights only grow")
    ap.add_argument("--rotated", choices=("skip", "compensate"), default="skip",
                    help="angle != 0 makes height a position input via the rotation pivot")
    ap.add_argument("--limit", type=int, default=0, help="first N designs only, for a dry run")
    a = ap.parse_args()

    ink_bottom = _ink()
    data = json.load(open(a.src))
    if a.limit:
        data = data[: a.limit]

    n_text = n_rot = n_grew = n_shrank = n_skip = 0
    grew_by, was_short = [], 0

    for entry in data:
        texts = entry.get("render_text") or []

        def fix(m):
            nonlocal n_text, n_rot, n_grew, n_shrank, n_skip, was_short
            raw = m.group(0)
            try:
                el = json.loads(raw)
            except Exception:
                return raw
            i = el.get("index")
            if not isinstance(i, int) or i >= len(texts) or not texts[i].strip():
                return raw
            if "height" not in el or "font_size" not in el or "width" not in el:
                return raw
            n_text += 1
            angle = float(el.get("angle") or 0)
            if angle != 0:
                n_rot += 1
                if a.rotated == "skip":
                    n_skip += 1
                    return raw
            try:
                bottom = ink_bottom(el, texts[i])
            except Exception:
                n_skip += 1
                return raw
            if bottom is None:
                n_skip += 1
                return raw
            want = int(math.ceil(bottom)) + a.margin
            old = el["height"]
            if want > old:
                was_short += 1
            if want > old or (a.shrink and want < old):
                out = raw
                if angle != 0:                       # keep the drawn result where it was
                    left, top = rotate_fix(el, want, angle)
                    out = set_field(set_field(out, "left", left), "top", top)
                out = set_field(out, "height", want)
                if want > old:
                    n_grew += 1
                    grew_by.append(want - old)
                else:
                    n_shrank += 1
                return out
            return raw

        for t in entry["conversations"]:
            if t["from"] == "gpt":
                t["value"] = OBJ.sub(fix, t["value"])

    with open(a.dst, "w") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=4)   # the curated files are indent=4

    grew_by.sort()
    print(f"designs           {len(data)}")
    print(f"text elements     {n_text}  (rotated {n_rot}, {a.rotated})")
    print(f"height too short  {was_short} ({was_short / max(n_text, 1):.1%})")
    print(f"grew              {n_grew}", end="")
    if grew_by:
        print(f"   median +{grew_by[len(grew_by)//2]}px, p95 +{grew_by[int(len(grew_by)*.95)]}px, "
              f"max +{grew_by[-1]}px")
    else:
        print()
    print(f"shrank            {n_shrank}")
    print(f"skipped           {n_skip}")
    print(f"\nwrote {a.dst} ({os.path.getsize(a.dst) / 1e6:.1f} MB)")


if __name__ == "__main__":
    sys.exit(main())

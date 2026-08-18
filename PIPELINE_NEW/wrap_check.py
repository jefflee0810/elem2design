"""Decide, per text element, whether wrap-to-fit is helping or shredding it.

    python PIPELINE_NEW/wrap_check.py --run <out-dir>
    python PIPELINE_NEW/wrap_check.py --run <out-dir> --threshold 1.5 --write

TWO QUESTIONS, NOT ONE

  1. Did wrapping change the line count?

     Exactly computable at inference -- the text is an INPUT to the predictor, not a label (its
     prompt carries `element 2: kind=text, text="WE DON\'T HAVE\\nANOTHER PLANET"`). Wrap it at the
     predicted width and compare to the newlines the text already had. No heuristic. About 19% of
     elements.

  2. Were those extra lines wanted?

     Question 1 cannot answer this, and it is the one that matters. A one-line string a designer
     means to flow across three lines is a CORRECT wrap, not damage. Measured on 290 elements whose
     line count changed, 10% were of that kind.

     The predicted height decides it:

         ratio = (ink height after wrapping at the predicted width) / (predicted height)

     A model that meant the text to wrap predicted a box tall enough for it (ratio ~1). One that
     meant a single line predicted a short box, and wrapping overflows it 2-3x.

         ratio 0.63   'Special offer'   1 -> 2 lines   intended
         ratio 3.72   'Fake fur coat'   1 -> 3 lines   the width is too narrow

So an element is flagged only when BOTH hold: wrapping changed the line count, and the height did
not allow for it.

WHY THE HEIGHT MEANS ANYTHING

The predictor is trained on heights that already account for wrapping (predictor_train_*_h.json:
each height covers the ink the renderer actually produces). A model that had learned that perfectly
would always predict a height matching its own width, and the ratio would carry no information. It
carries information because the model predicts height from the TEXT -- how many lines it means to
write -- more reliably than it predicts a width wide enough to hold them.

That also sets the threshold per checkpoint. On the group-order checkpoint, whose heights cover the
ink, unchanged elements sit at ratio ~0.94 (p90 1.06) and 1.3 has real margin. On the older one,
whose heights undershot, unchanged elements run to p90 1.33 and the boundary is blurred.

WHAT TO DO ABOUT A FLAGGED ELEMENT

Two options, and widening is usually the better one:

  widen  set width to the unwrapped ink width. Keeps wrap on (matching training), keeps the text
         inside its own box, and fixes the actual error -- the width.
  nowrap render this element without wrapping. Honours the predicted line structure, but opencole
         does not clip, so the text will overhang the box horizontally.

`--write` records the verdict per element in `<run>/wrap_check.json`; it changes no renders.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import renderer_env  # noqa: E402,F401  -- pin flags before opencole is imported

OBJ = re.compile(r"\{[^{}]*\}")
DEFAULT_THRESHOLD = 1.5


def _tools():
    """Imported late: opencole must not load before the renderer flags are pinned."""
    import skia

    from opencole.renderer import text_utils
    from opencole.renderer.auto_line import wrap_to_box
    from opencole.renderer.schema import TextElement

    from crello.util import renderer as _R

    fm = _R.font_manager
    faces: dict = {}

    def face(font, weight, style):
        k = (font, weight, style)
        if k not in faces:
            faces[k] = skia.Typeface.MakeFromData(fm.lookup(font, weight, style))
        return faces[k]

    def ink(el, text, do_wrap):
        """(width, height) of the drawn ink, measured from the element's top-left."""
        t = text
        if do_wrap and t.strip():
            t = wrap_to_box(t, float(el["width"]), str(el["font"]), float(el["font_size"]),
                            float(el.get("letter_spacing") or 0.0),
                            str(el.get("capitalize", "false")).lower() == "true")
        if not t.strip():
            return None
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
        x1 = y1 = -1e18
        x0 = 1e18
        for li, line in enumerate(text_utils.make_text_spans(e)):
            y = li * e.fontSize * (e.lineHeight or 1.0)
            blobs = [text_utils.make_text_blob(e, s, fm) for s in line]
            x = text_utils.get_textalign_offset(e.textAlign, e.width, blobs)
            for span, b in zip(line, blobs):
                s = (span.text.upper() if e.capitalize else span.text).strip("\n")
                if not s:
                    x += b.width
                    continue
                tf = face(e.font, "bold" if span.style.bold else "regular",
                          "bolditalic" if span.style.bold and span.style.italic
                          else "bold" if span.style.bold
                          else "italic" if span.style.italic else "regular")
                font = skia.Font(tf, int(e.fontSize))
                glyphs = font.textToGlyphs(s)
                if not glyphs:
                    x += b.width
                    continue
                pos = [xp + e.letterSpacing * i for i, xp in enumerate(font.getXPos(glyphs))]
                by = y - b.metrics.fAscent
                for g, p in zip(font.getBounds(glyphs), pos):
                    if not g.isEmpty():
                        x0 = min(x0, x + p + g.left())
                        x1 = max(x1, x + p + g.right())
                        y1 = max(y1, by + g.bottom())
                x += b.width
        if x1 < x0:
            return None
        return x1 - x0, y1

    def n_lines(el, text):
        t = wrap_to_box(text, float(el["width"]), str(el["font"]), float(el["font_size"]),
                        float(el.get("letter_spacing") or 0.0),
                        str(el.get("capitalize", "false")).lower() == "true")
        return t.count("\n") + 1

    return ink, n_lines


def check_run(run: str, threshold: float):
    ink, n_lines = _tools()
    out = []
    for d in sorted(os.listdir(run)):
        dd = os.path.join(run, d)
        if not os.path.isdir(dd) or not os.path.exists(os.path.join(dd, "meta.json")):
            continue
        meta = json.load(open(os.path.join(dd, "meta.json")))
        texts = meta.get("render_text") or []
        pred = os.path.join(dd, "prediction.txt")
        if not os.path.exists(pred):
            continue
        for m in OBJ.finditer(open(pred, encoding="utf-8").read()):
            try:
                el = json.loads(m.group(0))
            except Exception:
                continue
            i = el.get("index")
            if not isinstance(i, int) or i >= len(texts) or not texts[i].strip():
                continue
            if "font_size" not in el or "width" not in el or "height" not in el:
                continue
            if float(el.get("angle") or 0) != 0:
                continue          # rotation moves the ink; the ratio would not mean this
            try:
                w = ink(el, texts[i], do_wrap=True)
                n = ink(el, texts[i], do_wrap=False)
                lines_wrapped = n_lines(el, texts[i])
            except Exception:
                continue
            if w is None or n is None:
                continue
            H = max(float(el["height"]), 1.0)
            ratio = w[1] / H
            changed = lines_wrapped > texts[i].count("\n") + 1
            out.append({
                "design": d, "index": i,
                "ratio": round(ratio, 2),
                "wrap_changed_lines": changed,
                # both conditions: wrapping altered the text AND the height did not expect it
                "flagged": changed and ratio > threshold,
                "pred_w": el["width"], "pred_h": el["height"],
                "wrapped_ink_h": round(w[1], 1),
                "unwrapped_ink_h": round(n[1], 1),
                "suggest_width": math.ceil(n[0]) + 4,      # what the text needs unwrapped
                "lines_text": texts[i].count("\n") + 1,
                "lines_wrapped": lines_wrapped,
                "text": texts[i][:40],
            })
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                    help=f"wrapped ink height / predicted height (default {DEFAULT_THRESHOLD})")
    ap.add_argument("--write", action="store_true", help="save <run>/wrap_check.json")
    ap.add_argument("--show", type=int, default=10)
    a = ap.parse_args()

    rows = check_run(a.run, a.threshold)
    if not rows:
        raise SystemExit("no text elements found -- is this a finished run directory?")
    flagged = [r for r in rows if r["flagged"]]
    changed = [r for r in rows if r["wrap_changed_lines"]]
    intended = [r for r in changed if not r["flagged"]]

    print(f"text elements                    {len(rows)}")
    print(f"wrap changed the line count      {len(changed)} ({len(changed)/len(rows):.0%})"
          f"   (exact, no heuristic)")
    print(f"  of those, height allowed for it{len(intended):>4} "
          f"({len(intended)/max(len(changed),1):.0%})   -> intended wrap, left alone")
    print(f"  flagged (ratio > {a.threshold})         {len(flagged):>4} "
          f"({len(flagged)/max(len(changed),1):.0%})   -> width too narrow")

    print(f"\nworst {a.show}:")
    for r in sorted(flagged, key=lambda r: -r["ratio"])[: a.show]:
        print(f"  {r['design'][:22]:24} el {r['index']:>3}  ratio {r['ratio']:>5}  "
              f"w {r['pred_w']:>4} -> suggest {r['suggest_width']:>4}  "
              f"lines {r['lines_text']}->{r['lines_wrapped']}  {r['text']!r}")

    if a.write:
        p = os.path.join(a.run, "wrap_check.json")
        with open(p, "w", encoding="utf-8") as fh:
            json.dump({"threshold": a.threshold, "elements": rows}, fh,
                      ensure_ascii=False, indent=2)
        print(f"\nwrote {p}")


if __name__ == "__main__":
    main()

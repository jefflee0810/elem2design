"""Final text boxes: sized from the rendered ink, positioned so the render does not move.

The renderer is left alone -- `(left, top)` stays the drawing ORIGIN (baseline = top + |ascent|),
so the glyphs are not required to sit inside the box. What we fix is that crello's annotated boxes
are arbitrary: "GO" ships in a 480x132 box whose ink is 192x87. A box that loose is noise for a
model, and with wrap-to-fit it also decides the line breaking.

Per text element:

  1. policy   wrap-to-fit, unless the reviewer ticked `nowrap` (then it overflows on its own lines)
  2. lines    render the text under that policy; every later step uses THESE lines
  3. width    the narrowest width that still produces exactly those lines, + `--margin`
              (measured, then verified -- widening can pull a word up onto the previous line)
  4. height   the ink height measured with angle=0, i.e. in the element's own frame, so a rotated
              element gets the box it would have unrotated instead of the axis-aligned envelope
              of its rotated glyphs
  5. left/top corrected so the glyphs land exactly where they do today. Resizing moves text --
              centre/right alignment shifts it sideways (46% of elements) and rotation moves the
              pivot `(left+w/2, top+h/2)`. Rather than deriving each case, we render, measure the
              offset and subtract it, then re-measure to confirm.

Output (jsonl): {"id","split","elements":[{"index","box":[l,t,w,h] normalized,"lines","dx_fix",
                 "dy_fix","width_ratio","ok"}]}

Usage:
    python dataset/src/crello/build_final_boxes.py \
        --json dataset/dataset/json/train_edited.json --split train \
        --edits dataset/dataset/curation/curation_edits.jsonl \
        --out dataset/dataset/curation/final_boxes_train.jsonl
"""
import argparse
import json
import os
import re

import numpy as np
from tqdm import tqdm

from layoutlib.hfds import hfds_factory, hfds_helper_factory
from opencole.renderer.renderer import ExampleRenderer
from opencole.renderer.auto_line import wrap_to_box
import opencole.renderer.image_utils as _iu

try:
    from crello.extract_tight_bbox import render_rgb
    from crello.ink_anchor import _single_element
except ImportError:
    from extract_tight_bbox import render_rgb
    from ink_anchor import _single_element

DATASET = "crello"
_ELE_IMG = re.compile(r"ele_(\d+)\.png")
GPT_ELE = re.compile(r'\{[^{}]*?"index"[^{}]*?\}')
THR = 25


def gpt_elements(entry):
    """Text elements as the ANNOTATION states them -- the font and size the renderer will use.

    crello's raw `font_size` is a float (46.784) while the json carries it rounded (47), and the
    renderer takes `int(fontSize)`. Sizing a box from the raw value therefore makes it a pixel
    narrower than the text it will actually have to hold, which flips the line breaking on ~5% of
    elements. Everything downstream reads the json, so the box must be measured from the json too.
    """
    out = {}
    for turn in entry["conversations"]:
        if turn["from"] != "gpt":
            continue
        for m in GPT_ELE.findall(turn["value"]):
            try:
                o = json.loads(m)
            except Exception:
                continue
            if "font" in o and "index" in o:
                out[o["index"]] = o
    return out


def crello_index_map(entry):
    return {i: int(m.group(1)) for i, p in enumerate(entry.get("render_image", []))
            if (m := _ELE_IMG.search(p))}


def ink_bbox(ex, ci, helper, renderer, max_size, angle=None):
    """(x0, y0, x1, y1) of element ci's glyphs, alone on the canvas. angle=0 -> the element's
    own frame, which is the frame the annotation lives in."""
    s = _single_element(ex, ci)
    if angle is not None:
        s = dict(s)
        s["angle"] = [angle]
    b = render_rgb(s, helper, renderer, max_size, color_override=(0, (0, 0, 0)))
    w = render_rgb(s, helper, renderer, max_size, color_override=(0, (255, 255, 255)))
    m = np.abs(b.astype(np.int16) - w.astype(np.int16)).max(-1) > THR
    if not m.any():
        return None
    ys, xs = np.where(m)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def choose_width(lines, text, fam, isz, ls, cap, margin, wrapping, box_w=None):
    """Smallest width that actually reproduces `lines`, plus margin, as an integer px.

    The width is found by *verifying* with `wrap_to_box`, never by trusting a measurement: the
    wrapper accumulates per-word advances plus a space, while measuring the joined line applies
    `letter_spacing` across the whole string. With negative letter spacing (crello uses it) the
    joined measure comes out narrower than the wrapper needs, so a box sized from it splits the
    line. The result is also rounded up to whole pixels, because the annotation stores integers.
    """
    import math
    widest = max((_line_w(l, fam, isz, ls, cap) for l in lines if l.strip()), default=1.0)
    if not wrapping:                       # overflow: never wrapped, any width >= natural is fine
        return float(math.ceil(widest * (1.0 + margin)))

    want = "\n".join(lines)
    ok = lambda w: wrap_to_box(text, w, fam, isz, ls, cap) == want

    base = widest
    if not ok(base):                       # the measurement and the wrapper disagree
        merged = len(wrap_to_box(text, base, fam, isz, ls, cap).split("\n")) < len(lines)
        if merged:
            # The measurement is too WIDE: at that width the wrapper joins lines. Take the LARGEST
            # width below it that still reproduces `lines`, so the box stays as close to the ink as
            # possible. Searching for the *smallest* one instead collapses to ~0 whenever every
            # narrow width gives the same break -- text made of unbreakable tokens ("toNeverland")
            # wraps one-token-per-line at any width, so `ok` holds all the way down.
            lo = float(box_w) if (box_w and box_w < base and ok(float(box_w))) else None
            if lo is None:
                lo = base
                for _ in range(24):
                    lo *= 0.95
                    if ok(lo):
                        break
                else:
                    return float(math.ceil(widest))
            hi = base
            for _ in range(24):            # largest width that really works
                mid = (lo + hi) / 2
                if ok(mid):
                    lo = mid
                else:
                    hi = mid
            base = lo
        else:
            # Too NARROW: the lines split. `lines` came from wrapping at the original box width, so
            # that width is known-good and is the right ceiling -- searching upward without one
            # overshoots the working window and the lines merge instead.
            hi = float(box_w) if box_w and box_w > widest and ok(float(box_w)) else None
            if hi is None:
                hi = widest
                for _ in range(24):
                    hi *= 1.05
                    if ok(hi):
                        break
                else:
                    return float(math.ceil(widest))   # nothing works: stay tight, never merge
            lo = widest
            for _ in range(24):            # smallest width that really works
                mid = (lo + hi) / 2
                if ok(mid):
                    hi = mid
                else:
                    lo = mid
            base = hi

    target = base * (1.0 + margin)
    if not ok(target):                     # widening pulled a word up -> back off toward base
        lo, hi = base, target
        for _ in range(16):
            mid = (lo + hi) / 2
            if ok(mid):
                lo = mid
            else:
                hi = mid
        target = lo

    # The annotation stores integer pixels, and the working window can be narrower than 1 px of
    # slack (here [155.0, 157.5]) -- rounding UP leaves it and merges lines. Walk integers down
    # from the target to the tight bound and take the first that really reproduces `lines`.
    # The lower bound is floor(base), not ceil(base): `base` is a binary-search upper bound, so it
    # sits infinitesimally above the true minimum and ceil() would skip the one integer that works.
    # ok() vets every candidate anyway, so a slightly loose bound costs nothing.
    floor_t, low_b = int(math.floor(target)), max(1, int(math.floor(base)))
    for cand in range(floor_t, low_b - 1, -1):
        if cand >= 1 and ok(float(cand)):
            return float(cand)
    return float(max(1, int(math.ceil(base))))


_W_CACHE = {}


def _line_w(line, fam, isz, ls, cap):
    key = (line, fam, isz, ls, cap)
    if key not in _W_CACHE:
        from opencole.renderer.auto_line import _text_width
        _W_CACHE[key] = _text_width(line, fam, isz, ls, cap)
    return _W_CACHE[key]



def compute_box(ex, ci, W, H, ms, fam, isz, ls, cap, wrapping, margin, helper, renderer):
    """The curated box for ONE text element, plus the lines it is meant to show.

    Pulled out of main() so `serve_curation_editor` can render from exactly this. The editor's
    preview is only a promise about the final image if both arrive at the box the same way -- when
    they each had their own idea of it, the final render disagreed with what the reviewer approved.

    `ex` is the example as the reviewer has it: crello geometry, the annotation's font/size, and the
    edits already applied. Returns box in NORMALISED coords, or box=None when nothing is drawn.
    """
    text = ex["text"]
    width, left, top = ex["width"], ex["left"], ex["top"]
                # 1-2) the lines this element is meant to have
    shown = wrap_to_box(text[ci], width[ci] * W, fam, isz, ls, cap) if wrapping else text[ci]
    cur = dict(ex)
    t2 = list(text)
    t2[ci] = shown
    cur["text"] = t2

    target = ink_bbox(cur, ci, helper, renderer, ms)      # where the glyphs are today
    local = ink_bbox(cur, ci, helper, renderer, ms, angle=0.0)
    if target is None or local is None:
        return {"box": None, "lines": len(shown.split("\n")), "shown": shown,
                "width_px": 0.0, "dx_fix": 0.0, "dy_fix": 0.0, "ok": False}

    # 3-4) box size from the ink, in the element's own frame
    new_w = choose_width(shown.split("\n"), text[ci], fam, isz, ls, cap,
                         margin, wrapping, box_w=width[ci] * W)
    new_h = float(local[3] - local[1])

    # 5) put the glyphs back where they were
    l_px, t_px = left[ci] * W, top[ci] * H
    dx_fix = dy_fix = 0.0
    probe = dict(cur)
    for _ in range(4):   # 보정 반복: 정렬·회전 피벗이 얽히면 2회로는 덜 수렴
        wl, wt = list(cur["left"]), list(cur["top"])
        ww, wh = list(cur["width"]), list(cur["height"])
        wl[ci] = (l_px + dx_fix) / W
        wt[ci] = (t_px + dy_fix) / H
        ww[ci] = new_w / W
        wh[ci] = new_h / H
        probe = dict(cur)
        probe.update(left=wl, top=wt, width=ww, height=wh)
        got = ink_bbox(probe, ci, helper, renderer, ms)
        if got is None:
            break
        ex_, ey_ = target[0] - got[0], target[1] - got[1]
        if abs(ex_) < 1 and abs(ey_) < 1:
            break
        dx_fix += ex_
        dy_fix += ey_

    # The json stores left/top as WHOLE pixels, so the position has to be verified at a
    # whole pixel. Converging to a float and rounding afterwards moves the glyphs by up
    # to a pixel -- invisible on its own, but it is why the final render disagreed with
    # what the reviewer approved on most designs. Snap, re-measure, and step once more
    # if the snap cost a pixel.
    def _probe(li, ti):
        wl2, wt2 = list(cur["left"]), list(cur["top"])
        ww2, wh2 = list(cur["width"]), list(cur["height"])
        wl2[ci], wt2[ci] = li / W, ti / H
        ww2[ci], wh2[ci] = new_w / W, new_h / H
        p2 = dict(cur)
        p2.update(left=wl2, top=wt2, width=ww2, height=wh2)
        return p2, ink_bbox(p2, ci, helper, renderer, ms)

    li, ti = int(round(l_px + dx_fix)), int(round(t_px + dy_fix))
    probe, got = _probe(li, ti)
    if got is not None:
        ex_, ey_ = target[0] - got[0], target[1] - got[1]
        if ex_ or ey_:
            p3, g3 = _probe(li + ex_, ti + ey_)
            if g3 is not None and (abs(target[0] - g3[0]) + abs(target[1] - g3[1])
                                   < abs(ex_) + abs(ey_)):
                li, ti, probe, got = li + ex_, ti + ey_, p3, g3
        dx_fix, dy_fix = li - l_px, ti - t_px
    ok = got is not None and target[0] == got[0] and target[1] == got[1]
    return {"box": [(l_px + dx_fix) / W, (t_px + dy_fix) / H, new_w / W, new_h / H],
            "lines": len(shown.split("\n")), "shown": shown, "width_px": new_w,
            "dx_fix": dx_fix, "dy_fix": dy_fix, "ok": bool(ok)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--json", required=True)
    p.add_argument("--split", required=True, choices=["train", "test", "validation"])
    p.add_argument("--edits", default=None)
    p.add_argument("--decisions", default=None,
                   help="clip_review/decisions.tsv -- `keep` rows render as overflow")
    p.add_argument("--out", required=True)
    p.add_argument("--margin", type=float, default=0.03)
    p.add_argument("--only-ids", default=None, help="file with one design id per line")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    _orig = _iu.encode_surface                       # PNG: JPEG blocks would inflate every box
    _iu.encode_surface = lambda surface, format="png": _orig(surface, "png")

    edits = {}
    if args.edits and os.path.exists(args.edits):
        for line in open(args.edits):
            line = line.strip()
            if line:
                r = json.loads(line)
                if r.get("split") in (None, args.split):
                    edits[(r["id"], int(r["elem"]))] = r

    # `keep` in the clip review means "this element is meant to overflow, do not wrap". The editor
    # came later and wins wherever it touched an element (it re-confirmed 336 of these as `nowrap`),
    # but for elements the editor never opened the review decision is the only record there is --
    # reading only the editor silently wrapped them.
    keep = set()
    if args.decisions and os.path.exists(args.decisions):
        import csv
        for r in csv.DictReader(open(args.decisions), delimiter="\t"):
            if r.get("decision") == "keep" and r.get("split") in (None, args.split):
                keep.add((r["id"], int(r["elem"])))

    dd = hfds_factory(DATASET)
    helper = hfds_helper_factory(DATASET, features=dd[args.split].features)
    renderer = ExampleRenderer(features=helper.renderer_features)
    type_feat = helper.features["type"].feature
    fam_feat = helper.features["font"].feature
    text_name = helper.text_element_type_name
    id2idx = {x: i for i, x in enumerate(dd[args.split]["id"])}

    done = set()
    if args.resume and os.path.exists(args.out):
        for line in open(args.out):
            if line.strip():
                done.add(json.loads(line)["id"])
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    data = json.load(open(args.json))
    if args.only_ids:
        want = {l.strip() for l in open(args.only_ids) if l.strip()}
        data = [e for e in data if e["id"].split("__")[0] in want]
        stop = len(data)
    else:
        stop = len(data) if args.stop <= 0 else min(args.stop, len(data))
        data = data[max(0, args.start):stop]

    with open(args.out, "a" if args.resume else "w") as fout:
        for entry in tqdm(data, desc=f"{args.split}[{args.start}:{stop}]"):
            did = entry["id"].split("__")[0]
            if did in done or did not in id2idx:
                continue
            ex0 = dd[args.split][id2idx[did]]
            W, H = helper.get_canvas_size(ex0)
            ms = max(W, H)
            cm = crello_index_map(entry)
            rt = entry.get("render_text", [])
            gp = gpt_elements(entry)

            text = list(ex0["text"])
            font = list(ex0["font"])
            size = list(ex0["font_size"])
            left = list(ex0["left"])
            top = list(ex0["top"])
            width = list(ex0["width"])
            height = list(ex0["height"])
            for i, ci in cm.items():
                if i < len(rt) and ci < len(text):
                    text[ci] = rt[i]
                r = edits.get((did, i))
                if r and ci < len(text):
                    if r.get("font"):
                        try:
                            font[ci] = fam_feat.str2int(r["font"])
                        except Exception:
                            pass
                    if r.get("font_size"):
                        size[ci] = float(r["font_size"])
                    left[ci] += float(r.get("dx") or 0) / W
                    top[ci] += float(r.get("dy") or 0) / H
            ex = dict(ex0)
            ex.update(text=text, font=font, font_size=size, left=left, top=top,
                      width=width, height=height)

            out = []
            for i, ci in sorted(cm.items()):
                if ci >= ex["length"]:
                    continue
                tn = (type_feat.int2str(ex["type"][ci])
                      if isinstance(ex["type"][ci], int) else ex["type"][ci])
                if tn != text_name or not (text[ci] or "").strip():
                    continue
                # font/size exactly as the annotation (and therefore the renderer) will use them
                ann = gp.get(i) or {}
                fam = ann.get("font") or (fam_feat.int2str(font[ci])
                                          if isinstance(font[ci], int) else str(font[ci]))
                isz = int(ann["font_size"]) if ann.get("font_size") is not None else int(size[ci])
                ls = ex["letter_spacing"][ci]
                cap = bool(ex["capitalize"][ci])
                if (did, i) in edits:                 # the editor is the later record
                    wrapping = not edits[(did, i)].get("nowrap")
                else:
                    wrapping = (did, i) not in keep


                r = compute_box(ex, ci, W, H, ms, fam, isz, ls, cap, wrapping,
                                args.margin, helper, renderer)
                if r["box"] is None:
                    out.append({"index": i, "box": None, "lines": r["lines"], "ok": False})
                    continue
                shown, new_w, dx_fix, dy_fix, ok = (r["shown"], r["width_px"],
                                                    r["dx_fix"], r["dy_fix"], r["ok"])
                out.append({
                    "index": i, "crello_index": ci,
                    "box": r["box"],
                    "lines": len(shown.split("\n")),
                    "wrap": wrapping,
                    "dx_fix": round(dx_fix, 1), "dy_fix": round(dy_fix, 1),
                    "width_ratio": round(new_w / max(1e-6, width[ci] * W), 3),
                    "ok": bool(ok),
                })
            fout.write(json.dumps({"id": did, "split": args.split, "canvas": [W, H],
                                   "elements": out}, ensure_ascii=False) + "\n")
            fout.flush()
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

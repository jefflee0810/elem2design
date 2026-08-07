"""Interactive curation editor: fix text (\\n), font, font size and position, with live re-render.

The static html editor (`make_bbox_editor.py`) can only move things, because moving is the one edit
whose result can be precomputed. Changing the text or the font changes the glyphs, so the poster has
to be re-rendered -- hence a tiny server. Only the python stdlib is used (no flask), so it runs in
the same env as everything else.

Review queue = the two populations that still need a human:

    clip_review/decisions.tsv rows marked `keep`   -- text overflows its box and adding "\\n" was
                                                      rejected, so the fix is a narrower font / size
    overlap_classified_*.jsonl `manual` pairs      -- glyphs really collide; may need any of the
                                                      three edits

Each edit is stored per (split, id, element) and saved to `curation_edits.jsonl`:

    {"split","id","elem","text"?,"font"?,"font_size"?,"dx"?,"dy"?}

Only the keys the reviewer actually changed are written, so an untouched element produces no row.
`finalize_curated_json.py --edits` consumes this.

Usage:
    source setup_env.sh curation
    python dataset/src/crello/serve_curation_editor.py --port 8601
    # then open http://<host>:8601/
"""
import argparse
import csv
import io
import json
import os
import re
import threading
import urllib.parse
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Wrapping is left to the RENDERER, exactly as render_revised_images.py does it. The editor used to
# pre-wrap in python to honour the per-element `nowrap`, but that is no longer needed: a `nowrap`
# element gets a curated box wide enough that wrapping is a no-op, so the same global flag produces
# the right thing for both. Doing it any other way reintroduces the divergence this is meant to fix
# (the renderer skips wrapping when a per-character map is not uniform, python did not).
os.environ.setdefault("OPENCOLE_WRAP_TEXT", "1")

import numpy as np
from PIL import Image, ImageDraw

import datasets as ds
from layoutlib.hfds import hfds_factory, hfds_helper_factory
from opencole.renderer.renderer import ExampleRenderer
from opencole.renderer.auto_line import wrap_to_box

try:
    from crello.build_final_boxes import compute_box
    from crello.extract_tight_bbox import override_text, render_rgb
    from crello.ink_anchor import _single_element
    from crello.make_bbox_editor import cutout
    from crello.finalize_render_text import Wrapper
except ImportError:
    from build_final_boxes import compute_box
    from extract_tight_bbox import override_text, render_rgb
    from ink_anchor import _single_element
    from make_bbox_editor import cutout
    from finalize_render_text import Wrapper

BOX_COLORS = [(0, 200, 255), (255, 0, 200), (255, 200, 0), (0, 255, 120), (255, 120, 0)]

_ELE_IMG = re.compile(r"ele_(\d+)\.png")
_GPT_ELE = re.compile(r'\{[^{}]*?"index"[^{}]*?\}')
_CANVAS = re.compile(r"canvas width (\d+)px, canvas height (\d+)px")
_CANVAS_W = re.compile(r"width:?\s*(\d+)\s*px", re.IGNORECASE)
_CANVAS_H = re.compile(r"height:?\s*(\d+)\s*px", re.IGNORECASE)
LOCK = threading.Lock()


def crello_index_map(entry):
    return {i: int(m.group(1)) for i, p in enumerate(entry.get("render_image", []))
            if (m := _ELE_IMG.search(p))}


def canvas_size(first_human):
    m = _CANVAS.search(first_human)
    if m:
        return int(m.group(1)), int(m.group(2))
    w, h = _CANVAS_W.search(first_human), _CANVAS_H.search(first_human)
    return (int(w.group(1)), int(h.group(1))) if w and h else (None, None)


def resolve_order(n, targets):
    """Draw order as a list of original indices, after moving `targets` ({index: position}).

    Stacking is a permutation, so giving one element a new position has to push the others aside --
    remove-and-reinsert, the way a layers panel behaves. Applied in index order so the result does
    not depend on which edit the reviewer made first.
    """
    seq = list(range(n))
    for ci in sorted(targets):
        if ci in seq:
            seq.remove(ci)
            seq.insert(max(0, min(len(seq), targets[ci])), ci)
    return seq


def gpt_elements(entry):
    """Text elements as the annotation states them -- the font and size the renderer will use."""
    out = {}
    for turn in entry["conversations"]:
        if turn["from"] != "gpt":
            continue
        for m in _GPT_ELE.findall(turn["value"]):
            try:
                o = json.loads(m)
            except Exception:
                continue
            if "font" in o and "index" in o:
                out[o["index"]] = o
    return out


class Ctx:
    """Everything the request handlers need, loaded once."""

    def __init__(self, args):
        ds.disable_progress_bars()
        self.args = args
        self.dd = hfds_factory("crello")
        self.helper = hfds_helper_factory("crello", features=self.dd["train"].features)
        self.renderer = ExampleRenderer(features=self.helper.renderer_features)
        self.wrapper = Wrapper(self.renderer.font_manager)
        self.fam = self.helper.features["font"].feature
        self.type_feat = self.helper.features["type"].feature
        self.text_name = self.helper.text_element_type_name
        self.id2idx = {s: {x: i for i, x in enumerate(self.dd[s]["id"])} for s in ["train", "test"]}
        self.entries = {}
        for split in ["train", "test"]:
            p = f"{args.json_dir}/{split}{args.json_suffix}.json"
            if os.path.exists(p):
                for e in json.load(open(p)):
                    self.entries[e["id"].split("__")[0]] = e
        self.fonts = sorted(self.fam.names)
        self.suggest = {}
        if os.path.exists(args.font_suggestions):
            for line in open(args.font_suggestions):
                if line.strip():
                    r = json.loads(line)
                    self.suggest[(r["split"], r["id"], int(r["elem"]))] = r
        self.suspect_why = {}
        self._box_cache = {}
        self.tasks = self._build_tasks()
        self.edits = self._load_edits()
        print(f"{len(self.tasks)} designs queued, {len(self.edits)} saved edits, "
              f"{len(self.suggest)} font suggestions")

    # ---------------------------------------------------------------- queue
    def _build_tasks(self):
        want = defaultdict(lambda: {"elems": set(), "why": set()})
        tsv = self.args.clip_decisions
        rows = list(csv.DictReader(open(tsv, newline=""), delimiter="\t")) if os.path.exists(tsv) else []
        # `apply` rows were resolved by inserting "\n", but the policy changed: the text keeps its
        # original line structure and the renderer wraps to the box. The box is crello's, and it is
        # arbitrary -- so those elements now break wherever that width happens to fall ("2 FREE" /
        # "DRINKS"), which usually wants a smaller font rather than a different box. They need eyes.
        suspect = self._load_suspects()
        for r in rows:
            dec = (r.get("decision") or "").strip().lower()
            if dec == "apply" and self.args.skip_apply:
                continue
            k = (r["split"], r["id"])
            want[k]["elems"].add(int(r["elem"]))
            want[k]["why"].add("clip-keep" if dec == "keep" else "clip-apply")
            if (r["split"], r["id"], int(r["elem"])) in suspect:
                want[k]["why"].add("suspect-break")
        for split, did, elem in suspect:            # not all of these are in the clip review
            want[(split, did)]["elems"].add(elem)
            want[(split, did)]["why"].add("suspect-break")
        for split, did, elem in self._load_occluded():
            want[(split, did)]["elems"].add(elem)
            want[(split, did)]["why"].add("occluded")
        for f in self.args.classified:
            if not os.path.exists(f):
                continue
            for line in open(f):
                p = json.loads(line)
                if p["category"] != "manual":
                    continue
                k = (p["split"], p["id"])
                want[k]["elems"].update([p["i"], p["j"]])
                want[k]["why"].add("overlap")
        out = []
        for (split, did), v in want.items():
            if did in self.entries and did in self.id2idx.get(split, {}):
                out.append({"split": split, "id": did,
                            "elems": sorted(v["elems"]), "why": sorted(v["why"])})

        # `occluded` is deliberately last: it is appended to a queue someone is part-way through, and
        # anything ranked ahead of the existing rows would renumber them under the reviewer.
        def rank(t):
            if "overlap" in t["why"]:
                return 0
            if "clip-keep" in t["why"]:
                return 1
            if "suspect-break" in t["why"]:
                return 2
            if "clip-apply" in t["why"]:
                return 3
            return 4

        out.sort(key=lambda t: (rank(t), t["id"]))
        return out

    def _load_occluded(self):
        """Text elements that a later-drawn image/svg actually hides (find_text_occlusion.py).

        Read from the review sheet's `decisions.tsv` rather than the raw jsonl, so the editor shows
        exactly the rows on the sheets -- and skips any the reviewer has already marked `keep`.
        """
        out = set()
        path = self.args.occlusion
        if not path or not os.path.exists(path):
            return out
        for r in csv.DictReader(open(path, newline=""), delimiter="\t"):
            if (r.get("decision") or "").strip().lower() == "keep":
                continue                          # already judged intentional
            try:
                out.add((r["split"], r["id"], int(r["elem"])))
            except (KeyError, ValueError):
                continue
        return out

    def _load_suspects(self):
        """Elements whose wrap-to-fit break is an artifact of crello's box width.

        Produced by `find_suspect_breaks.py` (a full scan is too slow to do at startup). These are
        queued ahead of the rest, and they are NOT limited to the clip review -- an element whose
        text already had "\\n" was never flagged as overflowing, yet one of its own lines can still
        be a hair too wide for the box and get split ("MLK" / "DAY").
        """
        out = set()
        path = self.args.suspects
        if not path or not os.path.exists(path):
            return out
        for line in open(path):
            line = line.strip()
            if line:
                r = json.loads(line)
                out.add((r["split"], r["id"], int(r["elem"])))
                self.suspect_why[(r["split"], r["id"], int(r["elem"]))] = r
        return out

    def _suspect_breaks_unused(self, rows):
        """kept for reference: the same test, computed inline (too slow for startup)."""
        from opencole.renderer.auto_line import _text_width, wrap_to_box
        out = set()
        for split in ["train", "test"]:
            need = [r for r in rows if (r.get("decision") or "").strip().lower() == "apply"
                    and r["split"] == split and r["id"] in self.entries
                    and r["id"] in self.id2idx.get(split, {})]
            if not need:
                continue
            wcol = self.dd[split]["width"]
            lscol = self.dd[split]["letter_spacing"]
            capcol = self.dd[split]["capitalize"]
            for r in need:
                try:
                    did, i = r["id"], int(r["elem"])
                    entry = self.entries[did]
                    W, _ = canvas_size(entry["conversations"][0]["value"])
                    ci = crello_index_map(entry).get(i)
                    ann = gpt_elements(entry).get(i)
                    if ci is None or ann is None:
                        continue
                    txt = entry["render_text"][i]
                    row = self.id2idx[split][did]
                    fam, isz = ann["font"], int(ann["font_size"])
                    ls, cap = lscol[row][ci], bool(capcol[row][ci])
                    bw = wcol[row][ci] * W
                    toks = [x for x in re.split(r"\s+", txt) if x]
                    if not toks:
                        continue
                    if max(_text_width(x, fam, isz, ls, cap) for x in toks) > bw:
                        out.add((split, did, i))
                        continue
                    a = wrap_to_box(txt, bw, fam, isz, ls, cap)
                    b = wrap_to_box(txt, bw * 1.05, fam, isz, ls, cap)
                    if len(a.split("\n")) > len(b.split("\n")):
                        out.add((split, did, i))
                except Exception:
                    continue
        return out

    def _load_edits(self):
        e = {}
        if os.path.exists(self.args.edits):
            for line in open(self.args.edits):
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                e[(r["split"], r["id"], int(r["elem"]))] = r
        return e

    def save_edits(self, touched=None):
        """Merge this design's rows into the file on disk instead of overwriting it wholesale.

        Rewriting the whole file from memory loses anything written by another process -- or by a
        maintenance script -- since the server was started, which is exactly how a batch of reviewed
        edits got clobbered once. Re-reading first keeps the file authoritative for every key this
        request did not touch.
        """
        with LOCK:
            on_disk = {}
            if os.path.exists(self.args.edits):
                for line in open(self.args.edits):
                    line = line.strip()
                    if line:
                        try:
                            r = json.loads(line)
                            on_disk[(r["split"], r["id"], int(r["elem"]))] = r
                        except Exception:
                            pass
            if touched is None:                       # full flush (startup/repair)
                on_disk = dict(self.edits)
            else:
                for key in touched:
                    if key in self.edits:
                        on_disk[key] = self.edits[key]
                    else:
                        on_disk.pop(key, None)
            self.edits = on_disk
            tmp = self.args.edits + ".tmp"
            with open(tmp, "w") as f:
                for r in on_disk.values():
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            os.replace(tmp, self.args.edits)          # atomic: no half-written file

    # ---------------------------------------------------------------- render
    def example(self, split, did, ov, wrap=None):
        """crello example with curated text + the reviewer's overrides (+ wrap-to-fit)."""
        wrap = self.args.wrap if wrap is None else wrap
        ex = self.dd[split][self.id2idx[split][did]]
        entry = self.entries[did]
        ex = override_text(ex, entry)
        W, H = self.helper.get_canvas_size(ex)
        cm = crello_index_map(entry)
        ann = gpt_elements(entry)
        # The form only carries the elements it is showing, so an override map built from it alone
        # drops the saved edits of every other element -- the preview then depended on the "show all
        # text elements" checkbox and disagreed with the final render, which reads the edits file.
        # Seed from what is saved for this design; the form still wins wherever it has a value.
        base = {str(i): r for (s, d, i), r in self.edits.items() if s == split and d == did}
        for k, o in (ov or {}).items():
            base[str(k)] = {**base.get(str(k), {}), **o}
        ov = base
        text = list(ex["text"])
        font = list(ex["font"])
        size = list(ex["font_size"])
        left = list(ex["left"])
        top = list(ex["top"])
        # The size to draw at is the ANNOTATION's, not crello's raw float: the json carries it
        # rounded (46.784 -> 47) and the renderer takes int(), so drawing from crello gives 46 and
        # the reviewer approves a render the final annotation cannot reproduce. build_final_boxes
        # measures from the json for the same reason -- 18.6% of elements differ.
        for j, c in cm.items():
            o = ann.get(j)
            if o is not None and o.get("font_size") is not None and c < len(size):
                size[c] = float(int(o["font_size"]))
        for k, o in (ov or {}).items():
            ci = cm.get(int(k))
            if ci is None:
                continue
            if o.get("hide"):
                continue
            if o.get("text") is not None:
                text[ci] = o["text"]
            if o.get("font"):
                try:
                    font[ci] = self.fam.str2int(o["font"])
                except Exception:
                    pass
            if o.get("font_size"):
                try:
                    size[ci] = float(o["font_size"])
                except Exception:
                    pass
            left[ci] = left[ci] + float(o.get("dx") or 0) / W
            top[ci] = top[ci] + float(o.get("dy") or 0) / H
        ex = dict(ex)
        ex.update(text=text, font=font, font_size=size, left=left, top=top)

        if wrap:
            # Render from the CURATED box, computed right here with the very function the pipeline
            # uses. Showing crello's box instead made the preview a different picture from the final
            # image on most designs -- the reviewer approved something the annotation never produced.
            width, height = list(ex["width"]), list(ex["height"])
            for i, ci in sorted(cm.items()):
                if ci >= len(text):
                    continue
                tn = (self.type_feat.int2str(ex["type"][ci])
                      if isinstance(ex["type"][ci], int) else ex["type"][ci])
                if tn != self.text_name or not (text[ci] or "").strip():
                    continue
                o = (ov or {}).get(str(i), {})
                wrapping = not o.get("nowrap")
                fam = (self.fam.int2str(font[ci]) if isinstance(font[ci], int) else str(font[ci]))
                isz, ls = int(size[ci]), ex["letter_spacing"][ci]
                cap = bool(ex["capitalize"][ci])
                key = (split, did, ci, text[ci], fam, isz, wrapping,
                       round(left[ci], 6), round(top[ci], 6))
                r = self._box_cache.get(key)
                if r is None:
                    r = compute_box(ex, ci, W, H, max(W, H), fam, isz, ls, cap, wrapping,
                                    self.args.margin, self.helper, self.renderer)
                    if len(self._box_cache) > 4000:
                        self._box_cache.clear()
                    self._box_cache[key] = r
                if r["box"] is None:
                    continue
                l, t, w, h = r["box"]
                left[ci], top[ci], width[ci], height[ci] = l, t, w, h
            ex.update(text=text, left=left, top=top, width=width, height=height)

        targets = {}
        for k, o in (ov or {}).items():
            ci = cm.get(int(k))
            if ci is None or o.get("order") in (None, ""):
                continue
            try:
                targets[ci] = int(float(o["order"]))
            except (TypeError, ValueError):
                continue
        seq = resolve_order(ex["length"], targets)
        if seq != list(range(ex["length"])):
            n = ex["length"]
            ex = {k: ([v[i] for i in seq] if isinstance(v, list) and len(v) == n else v)
                  for k, v in ex.items()}
            pos = {old: new for new, old in enumerate(seq)}
            cm = {i: pos[c] for i, c in cm.items() if c in pos}
        return ex, W, H, cm

    def tight_box(self, ex, ci):
        """Ink bbox of element ci in canvas px, measured on the CURRENT (edited) example.

        Rendering one element alone costs ~3 ms, so drawing the real ink box on every preview is
        cheap enough to keep interactive -- and it is the box that actually ends up in the dataset.
        """
        W, H = self.helper.get_canvas_size(ex)
        s = _single_element(ex, ci)
        ms = max(W, H)
        b = render_rgb(s, self.helper, self.renderer, ms, color_override=(0, (0, 0, 0)))
        w = render_rgb(s, self.helper, self.renderer, ms, color_override=(0, (255, 255, 255)))
        m = np.abs(b.astype(np.int16) - w.astype(np.int16)).max(-1) > 25
        if not m.any():
            return None
        ys, xs = np.where(m)
        return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1

    @staticmethod
    def _dashed(d, box, color, dash=7, gap=5, w=2):
        x0, y0, x1, y1 = box
        for (ax, ay, bx, by) in ((x0, y0, x1, y0), (x0, y1, x1, y1),
                                 (x0, y0, x0, y1), (x1, y0, x1, y1)):
            n = max(abs(bx - ax), abs(by - ay))
            t = 0
            while t < n:
                e = min(t + dash, n)
                sx = ax + (bx - ax) * t / n if n else ax
                sy = ay + (by - ay) * t / n if n else ay
                ex = ax + (bx - ax) * e / n if n else bx
                ey = ay + (by - ay) * e / n if n else by
                d.line([sx, sy, ex, ey], fill=color, width=w)
                t = e + gap

    def render_png(self, split, did, ov, max_side, boxes=False, sel=None, hide=None, mark=None,
                   wrap=None):
        ex, W, H, cm = self.example(split, did, ov, wrap=wrap)
        if hide is not None and cm.get(int(hide)) is not None:
            t = list(ex["text"])
            t[cm[int(hide)]] = ""                 # backdrop for the live drag
            ex = dict(ex)
            ex["text"] = t
        arr = render_rgb(ex, self.helper, self.renderer, max(W, H))
        img = Image.fromarray(arr).convert("RGB")
        if mark is not None and cm.get(int(mark)) is not None:
            bb = self.tight_box(ex, cm[int(mark)])          # 드래그 중인 요소를 점선으로
            if bb is not None:
                self._dashed(ImageDraw.Draw(img), bb, (45, 221, 119))
        if boxes:
            d = ImageDraw.Draw(img)
            for n, k in enumerate(sorted((ov or {}), key=lambda x: int(x))):
                ci = cm.get(int(k))
                if ci is None:
                    continue
                bb = self.tight_box(ex, ci)
                if bb is None:
                    continue
                col = BOX_COLORS[n % len(BOX_COLORS)]
                wide = 5 if (sel is not None and str(sel) == str(k)) else 2
                d.rectangle(list(bb), outline=col, width=wide)
                d.text((bb[0] + 3, max(0, bb[1] - 15)), f"el{k}", fill=col)
        img.thumbnail((max_side, max_side), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=85)
        return buf.getvalue(), img.width, img.height, W, H

    def piece_png(self, split, did, elem, ov):
        """Alpha-matted cutout of one element, for the client to drag at 60 fps."""
        ex, W, H, cm = self.example(split, did, ov)
        ci = cm.get(int(elem))
        if ci is None:
            return None
        got = cutout(ex, ci, self.helper, self.renderer, max(W, H))
        if got is None:
            return None
        img, x0, y0 = got
        buf = io.BytesIO()
        img.save(buf, "PNG")
        return buf.getvalue(), x0, y0, img.width, img.height, W, H

    def elements(self, split, did, show_all=False):                   # element metadata for the form
        ex = self.dd[split][self.id2idx[split][did]]
        entry = self.entries[did]
        cm = crello_index_map(entry)
        flagged = set(next(t for t in self.tasks
                           if t["id"] == did and t["split"] == split)["elems"])
        # `order` is the crello index -- the draw order `ele_<n>.png` is numbered by. Show the
        # position the element actually renders at, i.e. after every saved move on this design, so
        # the number in the form always matches the picture.
        n_all = ex["length"]
        targets = {}
        for (s, d, i), r in self.edits.items():
            if s == split and d == did and r.get("order") is not None:
                c = cm.get(i)
                if c is not None:
                    targets[c] = int(r["order"])
        eff = {old: new for new, old in enumerate(resolve_order(n_all, targets))}

        # showing only the flagged elements means a neighbour that is in the way cannot be touched,
        # so `all=1` opens every text element of the design (flagged ones keep their badge)
        out = []
        for i in (sorted(cm) if show_all else sorted(flagged)):
            ci = cm.get(i)
            if ci is None:
                continue
            tn = self.type_feat.int2str(ex["type"][ci]) if isinstance(ex["type"][ci], int) else ex["type"][ci]
            if tn != self.text_name:
                # Image/svg elements carry no text to edit, but they are what usually hides a text
                # element, so they are listed for their `order` alone -- restacking the cover down
                # is often the better fix than pushing the text up.
                if not show_all:
                    continue
                sv = self.edits.get((split, did, i), {})
                W_, H_ = self.helper.get_canvas_size(ex)
                out.append({
                    "flagged": False, "kind": tn,
                    # an image is drawn into exactly its rect, so that rect is its extent
                    "ink": [round(ex["left"][ci] * W_), round(ex["top"][ci] * H_),
                            round(ex["width"][ci] * W_), round(ex["height"][ci] * H_)],
                    "canvas": [W_, H_],
                    "elem": i, "text": "", "font": None, "font_size": None,
                    "dx": sv.get("dx", 0), "dy": sv.get("dy", 0), "nowrap": False,
                    "orig_text": "", "orig_font": None, "orig_font_size": None,
                    "order": eff.get(ci, ci), "shown_order": eff.get(ci, ci),
                    "saved_order": sv.get("order"),
                    "n_elements": n_all, "suggest": [], "current_iou": None,
                })
                continue
            if show_all and not (entry["render_text"][i] or "").strip():
                continue
            saved = self.edits.get((split, did, i), {})
            bb = self.tight_box(override_text(ex, entry), ci)
            out.append({
                "flagged": i in flagged, "kind": tn,
                "ink": ([bb[0], bb[1], bb[2] - bb[0], bb[3] - bb[1]] if bb else None),
                "canvas": list(self.helper.get_canvas_size(ex)),
                "elem": i,
                "text": saved.get("text", entry["render_text"][i]),
                "font": saved.get("font", self.fam.int2str(ex["font"][ci])
                        if isinstance(ex["font"][ci], int) else str(ex["font"][ci])),
                "font_size": saved.get("font_size", round(float(ex["font_size"][ci]), 1)),
                "dx": saved.get("dx", 0), "dy": saved.get("dy", 0),
                "nowrap": bool(saved.get("nowrap")),
                "order": eff.get(ci, ci),
                "shown_order": eff.get(ci, ci),
                "saved_order": saved.get("order"),
                "n_elements": n_all,
                "orig_text": entry["render_text"][i],
                # 표시는 반올림하지만 "바뀌었는지"는 반드시 원본과 비교해야 한다
                "orig_font": (self.fam.int2str(ex["font"][ci])
                              if isinstance(ex["font"][ci], int) else str(ex["font"][ci])),
                "orig_font_size": float(ex["font_size"][ci]),
                "suggest": (self.suggest.get((split, did, i)) or {}).get("top", [])[:5],
                "current_iou": (self.suggest.get((split, did, i)) or {}).get("current_iou"),
            })
        return out


PAGE = """<!doctype html><meta charset="utf-8"><title>curation editor</title>
<style>
 body{font:13px/1.5 system-ui,sans-serif;margin:0;background:#111;color:#eee;display:flex}
 #side{width:430px;padding:12px;overflow:auto;height:100vh;box-sizing:border-box;background:#181818}
 #main{flex:1;padding:12px;overflow:auto;height:100vh;box-sizing:border-box;text-align:center}
 h3{margin:4px 0 10px}
 .el{border:1px solid #333;border-radius:6px;padding:8px;margin-bottom:10px;background:#1e1e1e}
 .el.sel{border-color:#2d7}
 label{display:block;color:#9a9;margin:6px 0 2px;font-size:11px}
 input,select,textarea{width:100%;box-sizing:border-box;background:#111;color:#eee;
   border:1px solid #444;border-radius:4px;padding:4px 6px;font:12px ui-monospace,monospace}
 textarea{height:52px;resize:vertical}
 .row{display:flex;gap:6px}.row>*{flex:1}
 button{font:13px system-ui;padding:6px 12px;margin:2px 4px 2px 0;cursor:pointer;border-radius:4px;
   border:1px solid #555;background:#222;color:#eee}
 button.primary{background:#2d7;color:#000;border-color:#2d7;font-weight:600}
 #stage{position:relative;display:inline-block;line-height:0}
 #img{max-width:100%;cursor:grab;outline:1px solid #333}
 .tag{display:inline-block;padding:1px 7px;border-radius:9px;background:#333;font-size:11px;margin-left:5px}
 .muted{color:#888}
 .sug{margin:2px 0 4px}
 .chip{display:inline-block;padding:2px 7px;margin:2px 3px 0 0;border-radius:9px;background:#243;
   border:1px solid #375;cursor:pointer;font-size:11px}
 .chip:hover{background:#2d7;color:#000}
 .chip b{color:#7fd}
 #busy{position:fixed;top:8px;right:12px;background:#2d7;color:#000;padding:3px 10px;
   border-radius:4px;display:none}
</style>
<div id="side">
 <div><button onclick="go(-1)">◀ 이전</button><button onclick="go(1)">다음 ▶</button>
      <input id="jump" style="width:66px;text-align:right" title="번호를 입력하고 Enter"
             onkeydown="if(event.key==='Enter'){jumpTo()}" onchange="jumpTo()">
      <span id="pos" class="muted"></span></div>
 <label style="display:inline;color:#9a9"><input type="checkbox" id="showall" style="width:auto"
    onchange="save(false).then(()=>load(cur))"> 이 디자인의 모든 요소 보기 (이미지 포함)</label>
 <label style="display:inline;color:#9a9;margin-left:10px"><input type="checkbox" id="wrap" checked
    style="width:auto" onchange="refresh()"> wrap-to-fit (박스 너비 자동 줄바꿈)</label>
 <h3 id="title"></h3>
 <div id="els"></div>
 <div id="saved" style="margin:6px 0;font-size:12px;color:#888"></div>
 <div id="warn" style="color:#fb5;margin:6px 0"></div>
 <button class="primary" onclick="save()">저장하고 다음 ▶</button>
 <button onclick="resetAll()">이 디자인 되돌리기</button>
 <p class="muted">이미지 위에서 드래그하면 <b>선택된 요소</b>가 이동합니다.
    텍스트의 줄바꿈은 실제 엔터로 입력하세요.</p>
</div>
<div id="main"><div id="stage"><img id="img"></div><div id="busy">렌더 중…</div></div>
<script>
let tasks=[], cur=0, els=[], sel=0, fonts=[];
const busy=document.getElementById('busy'), hud=document.getElementById('hud');
async function boot(){
  tasks=await (await fetch('/api/tasks')).json();
  fonts=await (await fetch('/api/fonts')).json();
  load(0);
}
let elsOwner=null, loading=false;          // els 가 어느 디자인 것인지 (저장 시 id 를 이걸로 쓴다)
async function load(i){
  loading=true; elsOwner=null;
  cur=(i+tasks.length)%tasks.length; sel=0;
  const t=tasks[cur];
  document.getElementById('pos').textContent=` / ${tasks.length}`;
  document.getElementById('jump').value=cur+1;
  document.getElementById('title').innerHTML=
    `${t.id} <span class="tag">${t.split}</span>`+t.why.map(w=>`<span class="tag">${w}</span>`).join('');
  const all=document.getElementById('showall').checked?1:0;
  els=await (await fetch(`/api/elements?split=${t.split}&id=${t.id}&all=${all}`)).json();
  canvasW=(els[0] && els[0].canvas) ? els[0].canvas[0] : 1;   // preload 전에 드래그해도 배율이 맞도록
  sel=0;                                   // 잉크가 가장 큰 요소를 기본 선택: 얇은 조각을 끌게 되면
  let best=-1;                             // 무엇을 옮기는지 안 보인다
  els.forEach((e,k)=>{ if(e.flagged===false) return;              // 검수 대상 중에서 고른다
                       const a=e.ink?e.ink[2]*e.ink[3]:0; if(a>best){best=a; sel=k;} });
  elsOwner={split:t.split, id:t.id}; loading=false;
  renderForm(); refresh();
}
function esc(t){return t.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');}
function selectEl(k){                      // 클래스만 바꾼다: 재생성하면 입력 중 포커스가 날아감
  const changed = sel!==k;
  sel=k;
  document.querySelectorAll('.el').forEach((d,i)=>{
    d.classList.toggle('sel', i===k);
    const s=d.querySelector('.selmark'); if(s) s.textContent = i===k ? '(선택됨 — 드래그 대상)' : '';
  });
  if(changed) refresh();                   // 선택이 바뀌면 컷아웃도 다시 받는다
}
function isText(e){ return e.kind===undefined || e.kind==='textElement'; }
function orderBox(e,k){                  // 이미지 요소는 order 만 편집 대상이다
  return `<div><label title="ele_*.png 의 * = 그리는 순서. 클수록 위">order 0-${e.n_elements-1}</label>
      <input id="o${k}" value="${e.order}" oninput="mark(${k})"
             style="${e.saved_order!=null?'border-color:#fb5':''}"></div>`;
}
function renderForm(){
  document.getElementById('els').innerHTML=els.map((e,k)=>!isText(e)?`
   <div class="el ${k===sel?'sel':''}" onclick="selectEl(${k})">
     <b>element ${e.elem}</b> <span class="tag">${esc(e.kind)}</span>
     <span class="muted selmark">${k===sel?'(선택됨 — 드래그 대상)':''}</span>
     <div class="row">
       <div><label>dx</label><input id="x${k}" value="${e.dx}" oninput="mark(${k})"></div>
       <div><label>dy</label><input id="y${k}" value="${e.dy}" oninput="mark(${k})"></div>
       ${orderBox(e,k)}
     </div>
   </div>`:`
   <div class="el ${k===sel?'sel':''}" onclick="selectEl(${k})">
     <b>element ${e.elem}</b>${e.flagged===false?'':' <span class="tag" style="background:#642">검수대상</span>'}
     <label style="display:inline;float:right;color:#fb5"><input type="checkbox" id="w${k}"
        ${e.nowrap?'checked':''} onchange="mark(${k})" style="width:auto"> overflow(줄바꿈 안 함)</label>
     <span class="muted selmark">${k===sel?'(선택됨 — 드래그 대상)':''}</span>
     <label>텍스트</label><textarea id="t${k}" oninput="mark(${k})">${esc(e.text)}</textarea>
     <label>폰트 ${e.current_iou!=null?`<span class="muted">(현재 preview 일치도 ${e.current_iou.toFixed(2)})</span>`:''}</label>
     ${e.suggest && e.suggest.length ? '<div class="sug">'+e.suggest.map(x=>
        `<span class="chip" onclick="pickFont(${k},'${x.font.replace(/'/g,"\\'")}')"
           title="preview 잉크 일치도 ${x.iou}">${esc(x.font)} <b>${x.iou.toFixed(2)}</b></span>`).join('')+'</div>' : ''}
     <select id="f${k}" onchange="mark(${k})">${fonts.map(f=>
        `<option value="${esc(f)}" ${f===e.font?'selected':''}>${esc(f)}</option>`).join('')}</select>
     <div class="row">
       <div><label>크기</label><input id="s${k}" value="${e.font_size}" oninput="mark(${k})"></div>
       <div><label>dx</label><input id="x${k}" value="${e.dx}" oninput="mark(${k})"></div>
       <div><label>dy</label><input id="y${k}" value="${e.dy}" oninput="mark(${k})"></div>
       ${orderBox(e,k)}
     </div>
   </div>`).join('');
}
function pickFont(k,f){ document.getElementById('f'+k).value=f; mark(k); }
function offscreen(e,dx,dy){            // 이동 후 잉크가 캔버스를 벗어나는가
  if(!e.ink||!e.canvas) return 0;
  const [x,y,w,h]=e.ink, [W,H]=e.canvas;
  const out=Math.max(0,-(x+dx))+Math.max(0,(x+dx+w)-W)+Math.max(0,-(y+dy))+Math.max(0,(y+dy+h)-H);
  return Math.round(out);
}
function warn(){
  const num=(id)=>{ const n=document.getElementById(id); return n?parseFloat(n.value)||0:0; };
  const bad=els.map((e,k)=>[k,offscreen(e,num('x'+k),num('y'+k))])   // 이미지 요소엔 dx/dy 칸이 없다
               .filter(r=>r[1]>0);
  document.getElementById('warn').innerHTML = bad.length
    ? bad.map(r=>`⚠ element ${els[r[0]].elem} 가 캔버스 밖으로 ${r[1]}px 나갔습니다`).join('<br>') : '';
}
function wrapOn(){ return document.getElementById('wrap').checked?1:0; }
function collect(){
  const ov={};
  els.forEach((e,k)=>{
    const o={order:document.getElementById('o'+k).value,
             dx:parseFloat(document.getElementById('x'+k).value)||0,
             dy:parseFloat(document.getElementById('y'+k).value)||0};
    if(isText(e)){
      o.text=document.getElementById('t'+k).value;
      o.font=document.getElementById('f'+k).value;
      o.font_size=document.getElementById('s'+k).value;
      o.nowrap=document.getElementById('w'+k).checked;
    }
    ov[e.elem]=o;
  });
  return ov;
}
let timer=null;
function mark(){ clearTimeout(timer); timer=setTimeout(refresh,450); }
async function refresh(){
  const t=tasks[cur]; busy.style.display='block';
  const ov=encodeURIComponent(JSON.stringify(collect()));
  try{ await showRender(`/api/render?split=${t.split}&id=${t.id}&ov=${ov}&wrap=${wrapOn()}`); }
  catch(e){ console.error(e); busy.textContent='렌더 실패 — 콘솔 확인'; return; }
  busy.style.display='none'; busy.textContent='렌더 중…';
  warn();
}
const img=document.getElementById('img');
let canvasW=1;                             // 화면 px <-> 캔버스 px 배율 (load 에서 확정)

img.setAttribute('draggable','false');
let inflight=false, pending=null, lastURL=null;
async function showRender(url){         // blob 으로 직접 넣는다: no-store 라 img.src 재사용은 재요청이 된다
  const r=await fetch(url);
  if(!r.ok) throw new Error('render '+r.status);
  const u=URL.createObjectURL(await r.blob());
  const prev=lastURL; lastURL=u; img.src=u;
  if(prev) URL.revokeObjectURL(prev);
}
async function liveRender(elem){        // 드래그 중: 요청은 하나만, 그 사이 움직인 건 최신 상태로 이어서
  if(inflight){ pending=elem; return; }
  inflight=true;
  try{
    const t=tasks[cur];
    const ov=encodeURIComponent(JSON.stringify(collect()));
    await showRender(`/api/render?split=${t.split}&id=${t.id}&ov=${ov}&mark=${elem}&wrap=${wrapOn()}`);
  }catch(e){ console.error(e); }
  inflight=false;
  if(pending!==null){ const e=pending; pending=null; liveRender(e); }
}
img.addEventListener('pointerdown',ev=>{
  if(!els.length || !document.getElementById('x'+sel) || canvasW<=1) return;
  ev.preventDefault();
  img.setPointerCapture(ev.pointerId);
  const scale=img.getBoundingClientRect().width/canvasW;
  const sx=ev.clientX, sy=ev.clientY;
  const xin=document.getElementById('x'+sel), yin=document.getElementById('y'+sel);
  const bx=parseFloat(xin.value)||0, by=parseFloat(yin.value)||0;
  const elem=els[sel].elem;
  let moved=false;
  function mv(m){
    const ddx=(m.clientX-sx)/scale, ddy=(m.clientY-sy)/scale;
    if(!moved && Math.abs(ddx)<1 && Math.abs(ddy)<1) return;
    moved=true;
    xin.value=Math.round(bx+ddx); yin.value=Math.round(by+ddy);   // 값은 즉시 확정
    hud.style.display='block';
    hud.style.left=(m.clientX+16)+'px'; hud.style.top=(m.clientY+16)+'px';
    hud.textContent='dx '+xin.value+'px   dy '+yin.value+'px';
    liveRender(elem);                                             // 실제 렌더로 미리보기
  }
  function done(){
    img.removeEventListener('pointermove',mv);
    img.removeEventListener('pointerup',done);
    img.removeEventListener('pointercancel',done);
    hud.style.display='none';
    if(moved) refresh();            // 점선 없는 최종 렌더
  }
  img.addEventListener('pointermove',mv);
  img.addEventListener('pointerup',done);
  img.addEventListener('pointercancel',done);
});
async function save(advance=true){        // 이동 전에도 자동 호출된다: 변경이 없으면 아무 것도 안 쓴다
  if(!els.length || loading || !elsOwner) return;   // 로딩 중이면 저장하지 않는다
  const t=elsOwner;                       // tasks[cur] 이 아니라 폼이 실제로 담고 있는 디자인
  const res = await fetch('/api/save',{method:'POST',body:JSON.stringify(
    {split:t.split,id:t.id,elems:els.map((e,k)=>isText(e)?({elem:e.elem,orig_text:e.orig_text,
      orig_font:e.orig_font,orig_font_size:e.orig_font_size,
      text:document.getElementById('t'+k).value,font:document.getElementById('f'+k).value,
      font_size:document.getElementById('s'+k).value,
      dx:parseFloat(document.getElementById('x'+k).value)||0,
      dy:parseFloat(document.getElementById('y'+k).value)||0,
      order:document.getElementById('o'+k).value,
      shown_order:e.shown_order, saved_order:e.saved_order,
      nowrap:document.getElementById('w'+k).checked}):({elem:e.elem,
      orig_text:'', text:'',                       // 이미지: 텍스트/폰트 항목이 없다
      dx:parseFloat(document.getElementById('x'+k).value)||0,
      dy:parseFloat(document.getElementById('y'+k).value)||0,
      order:document.getElementById('o'+k).value,
      shown_order:e.shown_order, saved_order:e.saved_order}))})});
  try{
    const j=await res.json();
    const n=(j.saved||[]).length;
    const fields=(j.saved||[]).map(r=>`el${r.elem}:${Object.keys(r).filter(
        x=>!['split','id','elem'].includes(x)).join('/')}`).join('  ');
    const st=document.getElementById('saved');
    st.textContent = n ? `✓ 저장됨 ${new Date().toLocaleTimeString()} — ${fields}`
                       : `✓ 저장됨 ${new Date().toLocaleTimeString()} — 변경 없음`;
    st.style.color = n ? '#2d7' : '#888';
  }catch(err){
    const st=document.getElementById('saved');
    st.textContent='✗ 저장 실패 — 콘솔 확인'; st.style.color='#f66';
  }
  if(advance) go(1);
}
async function jumpTo(){                 // 번호(1-based)를 입력하면 그 샘플로 바로 이동
  const v=parseInt(document.getElementById('jump').value,10);
  if(isNaN(v)){ document.getElementById('jump').value=cur+1; return; }
  await save(false);
  load(Math.min(Math.max(v,1),tasks.length)-1);
}
function resetAll(){ load(cur); }        // 저장하지 않고 화면만 되돌린다
async function go(d){ await save(false); load(cur+d); }   // 이동 시 자동 저장
boot();
</script>
"""


def make_handler(ctx):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, ctype, body):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            q = urllib.parse.parse_qs(u.query)
            try:
                if u.path == "/":
                    return self._send(200, "text/html; charset=utf-8", PAGE.encode())
                if u.path == "/api/tasks":
                    return self._send(200, "application/json", json.dumps(ctx.tasks).encode())
                if u.path == "/api/fonts":
                    return self._send(200, "application/json", json.dumps(ctx.fonts).encode())
                if u.path == "/api/elements":
                    d = ctx.elements(q["split"][0], q["id"][0],
                                     show_all=q.get("all", ["0"])[0] == "1")
                    return self._send(200, "application/json", json.dumps(d, ensure_ascii=False).encode())
                if u.path == "/api/render":
                    ov = json.loads(q.get("ov", ["{}"])[0])
                    hide = q.get("hide", [None])[0]
                    png, iw, ih, W, H = ctx.render_png(
                        q["split"][0], q["id"][0], ov, ctx.args.view_max,
                        boxes=q.get("boxes", ["0"])[0] == "1",
                        sel=q.get("sel", [None])[0],
                        hide=int(hide) if hide not in (None, "", "undefined") else None,
                        mark=(lambda m: int(m) if m not in (None, "", "undefined") else None)(
                            q.get("mark", [None])[0]),
                        wrap=(q["wrap"][0] == "1") if "wrap" in q else None)
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(png)))
                    self.send_header("X-Canvas", f"{W},{H}")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    return self.wfile.write(png)
                if u.path == "/api/piece":
                    ov = json.loads(q.get("ov", ["{}"])[0])
                    got = ctx.piece_png(q["split"][0], q["id"][0], q["elem"][0], ov)
                    if got is None:
                        return self._send(404, "text/plain", b"no ink")
                    png, x0, y0, pw, ph, W, H = got
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(png)))
                    self.send_header("X-Pos", f"{x0},{y0}")
                    self.send_header("X-Size", f"{pw},{ph}")
                    self.send_header("X-Canvas", f"{W},{H}")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    return self.wfile.write(png)
            except Exception as exc:                        # never let one bad design kill the server
                return self._send(500, "text/plain; charset=utf-8", f"{type(exc).__name__}: {exc}".encode())
            self._send(404, "text/plain", b"not found")

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            if urllib.parse.urlparse(self.path).path != "/api/save":
                return self._send(404, "text/plain", b"not found")
            split, did = body["split"], body["id"]
            touched = []
            for e in body["elems"]:
                key = (split, did, int(e["elem"]))
                touched.append(key)
                row = {"split": split, "id": did, "elem": int(e["elem"])}
                if e["text"] != e["orig_text"]:
                    row["text"] = e["text"]
                if e.get("font") and e["font"] != e.get("orig_font"):
                    row["font"] = e["font"]
                if e.get("font_size") not in (None, ""):
                    fs, ofs = float(e["font_size"]), e.get("orig_font_size")
                    # the form shows 1 decimal, so compare at that precision -- otherwise simply
                    # opening a design records 7.2 vs an original 7.19999 as an "edit"
                    if ofs is None or round(fs, 1) != round(float(ofs), 1):
                        row["font_size"] = fs
                if e.get("dx"):
                    row["dx"] = float(e["dx"])
                if e.get("dy"):
                    row["dy"] = float(e["dy"])
                if e.get("nowrap"):
                    row["nowrap"] = True           # 이 요소는 wrap 하지 말고 넘치게 렌더한다
                if e.get("order") not in (None, ""):
                    # the form shows the EFFECTIVE position, which moves when a sibling is moved, so
                    # "changed" means "differs from what was shown" -- and an untouched field must
                    # still keep an order already on file rather than silently dropping it
                    v = int(float(e["order"]))
                    if v != int(e.get("shown_order", v)):
                        row["order"] = v
                    elif e.get("saved_order") is not None:
                        row["order"] = int(e["saved_order"])
                # only keep rows that actually change something
                if len(row) > 3:
                    ctx.edits[key] = row
                else:
                    ctx.edits.pop(key, None)
            ctx.save_edits(touched)
            saved = [ctx.edits[k] for k in touched if k in ctx.edits]
            self._send(200, "application/json", json.dumps(
                {"ok": True, "saved": saved}, ensure_ascii=False).encode())

    return H


def main():
    repo = "/home/cvlab19/project/jaeho/elem2design"
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--json-dir", default=f"{repo}/dataset/dataset/json")
    p.add_argument("--json-suffix", default="_newline_normalized_v2",
                   help="the PRISTINE base the pipeline edits from. Must not be a json that already "
                        "has the edits applied (_edited): `orig_text` is read from here, so an edit "
                        "baked into the base looks like 'no change' and is dropped on the next save")
    p.add_argument("--occlusion",
                   default=f"{repo}/dataset/dataset/curation/occlusion_review/decisions.tsv",
                   help="occlusion review sheet: text hidden by a later image/svg element")
    p.add_argument("--suspects",
                   default=f"{repo}/dataset/dataset/curation/suspect_breaks.jsonl",
                   help="find_suspect_breaks.py output: breaks caused by the box width")
    p.add_argument("--skip-apply", action="store_true",
                   help="leave clip_review `apply` rows out of the queue (old behaviour)")
    p.add_argument("--clip-decisions", default=f"{repo}/dataset/dataset/curation/clip_review/decisions.tsv")
    p.add_argument("--classified", nargs="+",
                   default=[f"{repo}/dataset/dataset/curation/overlap_classified_train.jsonl",
                            f"{repo}/dataset/dataset/curation/overlap_classified_test.jsonl"])
    p.add_argument("--edits", default=f"{repo}/dataset/dataset/curation/curation_edits.jsonl")
    p.add_argument("--font-suggestions",
                   default=f"{repo}/dataset/dataset/curation/font_suggestions.jsonl",
                   help="suggest_fonts.py output: fonts ranked by ink-IoU against the preview")
    p.add_argument("--margin", type=float, default=0.03,
                   help="must match build_final_boxes --margin or the preview lies")
    p.add_argument("--port", type=int, default=8601)
    p.add_argument("--view-max", type=int, default=760)
    p.add_argument("--no-wrap", dest="wrap", action="store_false",
                   help="disable wrap-to-fit (the runtime renderer wraps, so the editor does too)")
    p.set_defaults(wrap=True)
    args = p.parse_args()

    ctx = Ctx(args)
    srv = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(ctx))
    print(f"editor on http://0.0.0.0:{args.port}/   (edits -> {args.edits})")
    srv.serve_forever()


if __name__ == "__main__":
    main()

"""Browse a run directory: per-turn plan, the N candidates, the judge's pick, and the final render.

    source setup_env.sh
    python PIPELINE_NEW/serve_results.py --run /data/jaeho/jaeho/RESULTS/PIPELINE_TEST/run1 --port 8610

stdlib http.server rather than streamlit (which the other viewer here uses): a run is ~100 designs
with ~20 images each, and streamlit reruns the whole script per interaction.

Beyond browsing, the index scores every design for **wrap damage**, which is the thing that is hard
to eyeball: the predicted box width is what the renderer wraps to, so a box that is narrower than the
text needs silently shreds it into extra lines. For each text element we re-wrap at the predicted
width and compare the line count to the element's own text, and flag the ones that grew. Sorting by
that puts the broken samples first instead of making you scroll for them.

`/bbox` overlays the predicted TEXT boxes on the final render, which is what makes a bad wrap obvious
-- you can see the box the text was forced into.

Browsing speed comes from two things, because a run's images are big and numerous (367 designs at
~450 KB per render meant 324 MB for one look at the index, re-fetched in full every time you came
back from a design page):

  * `?w=N` on any image route serves a downscaled JPEG instead, cached on disk under `<run>/.thumbs`.
    The grid asks for 320px-wide thumbs, which is ~30x less to move.
  * every image answers with an ETag and `immutable`, so returning to the index costs nothing --
    a finished run's files never change, and the ETag covers mtime+size for one that is still being
    written.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import os
import re
import sys
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import renderer_env  # noqa: E402,F401  -- pin flags before opencole is imported

OBJ = re.compile(r"\{.*?\}", re.DOTALL)
POS = re.compile(r"^pos_(\d+)$")
NUM_BINS = 224
LOCK = threading.Lock()

BOX_COLOR = (0, 200, 255)
OVERFLOW_COLOR = (255, 60, 60)
GT_COLOR = (60, 200, 90)

CURATED = "/home/cvlab19/project/junhwan/POSTERGEN/DATA_GENERATION_PIPELINE/data/{split}_curated_final.json"
# The GT render is the curated one -- the same annotation the models were trained against.
GT_RENDER = "/data2/jaeho/crello_images_revised/{did}/layer_4.png"
_GPT_ELE = re.compile(r'\{[^{}]*?"index"[^{}]*?\}')


GRID_W = 320      # index cards render at ~230px, so this still has room on a retina screen
CAND_W = 460      # candidate strip on the design page
ELEM_W = 200      # the little element assets


class Thumbs:
    """Downscaled JPEGs of the run's images, memoised in RAM and on disk.

    Keyed by the source's (mtime, size) as well as its path, so re-running a design invalidates its
    thumbs rather than serving the previous run's picture. Alpha is flattened onto white because
    that is the background the page shows them against anyway.
    """

    def __init__(self, root: str, enabled: bool = True):
        self.dir = os.path.join(root, ".thumbs")
        self.mem: dict[str, bytes] = {}
        self.enabled = enabled
        self.lock = threading.Lock()
        if enabled:
            try:
                os.makedirs(self.dir, exist_ok=True)
            except OSError:
                self.dir = ""      # read-only run directory: RAM only, still fine

    def key(self, path: str, width: int) -> str:
        st = os.stat(path)
        raw = f"{os.path.realpath(path)}|{st.st_mtime_ns}|{st.st_size}|{width}"
        return hashlib.sha1(raw.encode()).hexdigest()

    def get(self, path: str, width: int) -> bytes | None:
        """Thumb bytes, or None to fall back to serving the original."""
        if not self.enabled:
            return None
        try:
            k = self.key(path, width)
        except OSError:
            return None
        if k in self.mem:
            return self.mem[k]
        disk = os.path.join(self.dir, k + ".jpg") if self.dir else ""
        if disk and os.path.exists(disk):
            try:
                with open(disk, "rb") as fh:
                    body = fh.read()
                self.mem[k] = body
                return body
            except OSError:
                pass
        body = self._make(path, width)
        if body is None:
            return None
        self.mem[k] = body
        if disk:
            try:                                   # tmp+rename so a concurrent read never sees half
                tmp = f"{disk}.{os.getpid()}.{threading.get_ident()}"
                with open(tmp, "wb") as fh:
                    fh.write(body)
                os.replace(tmp, disk)
            except OSError:
                pass
        return body

    def _make(self, path: str, width: int) -> bytes | None:
        from PIL import Image

        try:
            with Image.open(path) as im:
                im.load()
                if im.mode in ("RGBA", "LA", "P"):
                    im = im.convert("RGBA")
                    flat = Image.new("RGB", im.size, "white")
                    flat.paste(im, mask=im.split()[-1])
                    im = flat
                else:
                    im = im.convert("RGB")
                if im.width > width:
                    im = im.resize((width, max(1, round(im.height * width / im.width))),
                                   Image.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=82, optimize=True)
                return buf.getvalue()
        except Exception:
            return None

    def prewarm(self, jobs):
        """Build the index's thumbs in the background so the first look is already fast."""
        def work():
            for path, width in jobs:
                if os.path.exists(path):
                    self.get(path, width)
            print(f"[viewer] thumbs ready ({len(self.mem)} cached)")

        threading.Thread(target=work, daemon=True).start()


def px(value, dim):
    """pos_N -> pixels; a plain number is already pixels."""
    if isinstance(value, str):
        m = POS.match(value)
        if m:
            return round(int(m.group(1)) / (NUM_BINS - 1) * dim)
        try:
            return int(float(value))
        except ValueError:
            return 0
    return int(value) if isinstance(value, (int, float)) else 0


class Run:
    def __init__(self, root: str):
        self.root = root
        self.summary = {}
        p = os.path.join(root, "summary.jsonl")
        if os.path.exists(p):
            for line in open(p):
                line = line.strip()
                if line:
                    d = json.loads(line)
                    if "design_id" in d:
                        self.summary[d["design_id"]] = d
        # directories are named "<dataset index>_<design id>", so they list in dataset order.
        # `ids` stays the directory name -- the key for anything on disk -- and `design_id()`
        # gives the bare id, which is what GT paths and summary.jsonl are keyed by.
        dirs = [d for d in os.listdir(root)
                if os.path.isdir(os.path.join(root, d))
                and os.path.exists(os.path.join(root, d, "meta.json"))]

        self._did: dict[str, str] = {}
        self._order: dict[str, int] | None = None
        self.ids = sorted(dirs, key=self.sample_no)
        self.config = {}
        cp = os.path.join(root, "run_config.json")
        if os.path.exists(cp):
            self.config = json.load(open(cp))
        self._wrap_cache: dict[str, dict] = {}
        self._bbox_cache: dict[str, bytes] = {}
        self._gt: dict[str, dict] = {}
        self._gt_split = None
        self.thumbs = Thumbs(root)

    def gt_path(self, did):
        return GT_RENDER.format(did=self.design_id(did) if did in self.ids else did)

    def sample_no(self, did):
        """The design's position in its split. From the directory prefix when a run wrote one,
        otherwise looked up in the curated json so older runs still list in dataset order."""
        head, _, _tail = did.partition("_")
        if head.isdigit():
            return int(head)
        if self._order is None:
            self._order = {}
            try:
                split = json.load(open(os.path.join(self.root, did, "meta.json")))["split"]
                with open(CURATED.format(split=split)) as fh:
                    self._order = {e["id"]: i for i, e in enumerate(json.load(fh))}
            except Exception:
                pass
        return self._order.get(self.design_id(did), 1 << 30)

    def design_id(self, did):
        """Bare design id for a directory name, from meta.json rather than by splitting the name."""
        if did not in self._did:
            try:
                with open(os.path.join(self.root, did, "meta.json")) as fh:
                    self._did[did] = json.load(fh)["design_id"]
            except Exception:
                self._did[did] = did.split("_", 1)[-1]
        return self._did[did]

    def gt(self, did, split):
        """GT boxes, so the table can say whether a bad wrap came from a wrong width."""
        did = self.design_id(did)
        if self._gt_split != split:
            self._gt, self._gt_split = {}, split
            path = CURATED.format(split=split)
            if os.path.exists(path):
                for e in json.load(open(path)):
                    d = e["id"].split("__")[0]
                    g = {}
                    for t in e["conversations"]:
                        if t["from"] != "gpt":
                            continue
                        for m in _GPT_ELE.findall(t["value"]):
                            try:
                                o = json.loads(m)
                            except json.JSONDecodeError:
                                continue
                            if "font" in o and "index" in o:
                                g[o["index"]] = o
                    self._gt[d] = g
        return self._gt.get(did, {})

    def dir(self, did):
        return os.path.join(self.root, did)

    def meta(self, did):
        return json.load(open(os.path.join(self.dir(did), "meta.json")))

    def turns(self, did):
        d = self.dir(did)
        return sorted(t for t in os.listdir(d) if t.startswith("turn_"))

    def elements(self, did):
        """Predicted elements, keyed by index, from the accumulated prediction string."""
        p = os.path.join(self.dir(did), "prediction.txt")
        if not os.path.exists(p):
            return {}
        out = {}
        for chunk in OBJ.findall(open(p).read()):
            try:
                e = json.loads(chunk)
            except json.JSONDecodeError:
                continue
            if isinstance(e.get("index"), int):
                out[e["index"]] = e
        return out

    # ------------------------------------------------------------------ wrap damage
    def wrap_report(self, did) -> dict:
        """Per text element: lines the annotation implies vs lines the predicted box forces."""
        if did in self._wrap_cache:
            return self._wrap_cache[did]
        with LOCK:
            try:
                from opencole.renderer.auto_line import _text_width, wrap_to_box
            except Exception as exc:
                return {"error": str(exc), "rows": [], "n_bad": 0}
            meta = self.meta(did)
            W, H = meta["canvas"]
            texts = meta["render_text"]
            gt = self.gt(did, meta.get("split", "test"))
            rows, n_bad = [], 0
            for idx, e in sorted(self.elements(did).items()):
                if idx >= len(texts) or texts[idx] == "":
                    continue
                text = texts[idx]
                w = px(e.get("width", 0), W)
                fam = e.get("font") or "Montserrat"
                size = int(e.get("font_size") or 32)
                ls = float(e.get("letter_spacing") or 0.0)
                cap = str(e.get("capitalize", "false")).lower() == "true"
                try:
                    shown = wrap_to_box(text, max(1, w), fam, size, ls, cap)
                    widest = max((_text_width(l, fam, size, ls, cap)
                                  for l in shown.split("\n") if l.strip()), default=0.0)
                except Exception:
                    continue
                base = len([l for l in text.split("\n")])
                got = len(shown.split("\n"))
                # box narrower than the widest word => the break points are arbitrary
                too_narrow = widest > w + 1
                bad = got > base or too_narrow
                n_bad += bool(bad)
                g = gt.get(idx) or {}
                gw = g.get("width")
                rows.append({
                    "index": idx, "box_w": w, "gt_w": gw,
                    "ratio": (round(w / gw, 2) if gw else None),
                    "lines_text": base, "lines_render": got,
                    "too_narrow": too_narrow, "bad": bad,
                    "gt_box": ([g.get("left"), g.get("top"), gw, g.get("height")]
                               if gw is not None else None),
                    "text": text[:60], "shown": shown[:120], "font": fam, "size": size,
                })
            rep = {"rows": rows, "n_bad": n_bad, "n_text": len(rows)}
            self._wrap_cache[did] = rep
            return rep

    # ------------------------------------------------------------------ bbox overlay
    def bbox_png(self, did) -> bytes:
        """Memoised: this redraws the whole canvas, and the design page requests it on every visit."""
        if did not in self._bbox_cache:
            self._bbox_cache[did] = self._bbox_png(did)
        return self._bbox_cache[did]

    def _bbox_png(self, did) -> bytes:
        from PIL import Image, ImageDraw

        d = self.dir(did)
        final = os.path.join(d, "final.png")
        meta = self.meta(did)
        W, H = meta["canvas"]
        img = (Image.open(final).convert("RGB") if os.path.exists(final)
               else Image.new("RGB", (W, H), "white"))
        if img.size != (W, H):
            img = img.resize((W, H))
        # dim the render so the boxes read clearly
        img = Image.blend(img, Image.new("RGB", img.size, "white"), 0.45)
        dr = ImageDraw.Draw(img)
        rep = {r["index"]: r for r in self.wrap_report(did).get("rows", [])}
        texts = meta["render_text"]
        scale = max(1, round(max(W, H) / 900))
        for idx, e in sorted(self.elements(did).items()):
            if idx >= len(texts) or texts[idx] == "":
                continue
            x, y = px(e.get("left", 0), W), px(e.get("top", 0), H)
            w, h = px(e.get("width", 0), W), px(e.get("height", 0), H)
            bad = rep.get(idx, {}).get("bad")
            color = OVERFLOW_COLOR if bad else BOX_COLOR
            g = rep.get(idx, {}).get("gt_box")
            if g and all(v is not None for v in g):
                dr.rectangle([g[0], g[1], g[0] + g[2], g[1] + g[3]],
                             outline=GT_COLOR, width=1 * scale)
            dr.rectangle([x, y, x + w, y + h], outline=color, width=2 * scale)
            label = f"{idx}"
            if bad:
                label += f"  {rep[idx]['lines_text']}->{rep[idx]['lines_render']}줄"
            ty = max(0, y - 14 * scale)
            dr.rectangle([x, ty, x + 9 * scale * len(label), ty + 14 * scale], fill=color)
            dr.text((x + 2 * scale, ty + 2 * scale), label, fill=(0, 0, 0))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()


# --------------------------------------------------------------------------- html

CSS = """
body{background:#141416;color:#ddd;font:13px/1.5 -apple-system,system-ui,sans-serif;margin:0;padding:16px}
a{color:#6cf;text-decoration:none} a:hover{text-decoration:underline}
h1,h2,h3{color:#fff;margin:14px 0 8px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:12px}
.pair{display:flex;gap:5px;justify-content:center}
.pair img{max-width:100%;max-height:150px}
.card{background:#1e1e22;border-radius:6px;padding:8px;text-align:center}
.card img{max-width:100%;max-height:170px;border-radius:3px;background:#fff}
.bad{color:#f66;font-weight:600} .ok{color:#7d7}
.turn{background:#1b1b1f;border-radius:8px;padding:14px;margin:16px 0}
.cands{display:flex;gap:12px;flex-wrap:wrap;margin-top:10px}
.cand{background:#232329;border-radius:6px;padding:8px;width:230px}
.cand img{width:100%;background:#fff;border-radius:3px}
.chosen{outline:3px solid #2d7}
.plan{background:#232329;border-radius:6px;padding:10px;margin:8px 0;white-space:pre-wrap}
.muted{color:#999} .tag{background:#333;border-radius:3px;padding:1px 6px;margin-right:4px;font-size:11px}
table{border-collapse:collapse;margin:8px 0} td,th{border:1px solid #333;padding:3px 8px;font-size:12px}
.els{display:flex;gap:8px;flex-wrap:wrap;margin:8px 0}
.el{background:#232329;border-radius:5px;padding:6px;width:104px;text-align:center}
.el img{max-width:92px;max-height:92px;background:#fff;border-radius:3px}
.eltext{background:#fff;color:#111;border-radius:3px;padding:4px;height:92px;overflow:hidden;
  font-size:10px;display:flex;align-items:center;justify-content:center;word-break:break-word}
.big{display:flex;gap:14px;flex-wrap:wrap} .big img{max-width:30vw;max-height:66vh;background:#fff;border-radius:4px}
pre{background:#232329;padding:8px;border-radius:4px;overflow-x:auto;font-size:11px}
"""


def page(title, body):
    return (f"<!doctype html><meta charset='utf-8'><title>{html.escape(title)}</title>"
            f"<style>{CSS}</style>{body}").encode("utf-8")


def esc(x):
    return html.escape(str(x))


def index_html(run: Run, sort: str) -> bytes:
    rows = []
    for did in run.ids:
        s = run.summary.get(run.design_id(did), {})
        rep = run.wrap_report(did) if sort == "wrap" else None
        rows.append((did, s, rep))
    if sort == "wrap":
        rows.sort(key=lambda r: -(r[2]["n_bad"] if r[2] else 0))
    elif sort == "name":
        rows.sort(key=lambda r: run.design_id(r[0]))
    elif sort == "fallback":
        rows.sort(key=lambda r: -(r[1].get("fallbacks") or 0))

    cards = []
    for did, s, rep in rows:
        badge = ""
        if rep and rep["n_bad"]:
            badge = f"<div class='bad'>wrap 의심 {rep['n_bad']}/{rep['n_text']}</div>"
        fb = s.get("fallbacks") or 0
        cards.append(
            f"<div class='card'><a href='/d/{did}'><div class='pair'>"
            f"<div><img loading='lazy' width='{GRID_W}' src='/gt/{did}?w={GRID_W}'>"
            f"<div class='muted' style='font-size:10px'>GT</div></div>"
            f"<div><img loading='lazy' width='{GRID_W}' src='/img/{did}/final.png?w={GRID_W}'>"
            f"<div class='muted' style='font-size:10px'>pred</div></div></div></a>"
            f"<div style='font-size:11px' class='muted'>"
            f"<b>#{run.sample_no(did)}</b> {esc(run.design_id(did))[:12]}…</div>"
            f"<div>{s.get('turns','?')}턴 · {s.get('assigned','?')}/{s.get('n_elements','?')}</div>"
            f"{'<div class=bad>fallback ' + str(fb) + '</div>' if fb else ''}{badge}</div>"
        )
    cfg = run.config.get("renderer", {})
    head = (f"<h1>{esc(os.path.basename(run.root))} — {len(run.ids)} designs</h1>"
            f"<div class='muted'>renderer: {esc(cfg)} · N={esc(run.config.get('n','?'))} "
            f"· order={esc(run.config.get('order','?'))}</div>"
            f"<div style='margin:10px 0'>정렬: "
            f"<a href='/?sort=id'>샘플 번호</a> · "
            f"<a href='/?sort=name'>design id</a> · "
            f"<a href='/?sort=wrap'>wrap 의심 많은 순</a> · "
            f"<a href='/?sort=fallback'>fallback 순</a></div>")
    return page("run", head + "<div class='grid'>" + "".join(cards) + "</div>")


def design_html(run: Run, did: str) -> bytes:
    d = run.dir(did)
    meta = run.meta(did)
    s = run.summary.get(run.design_id(did), {})
    rep = run.wrap_report(did)
    out = [f"<a href='/'>← 목록</a><h1>{esc(did)}</h1>",
           f"<div class='muted'>{meta['canvas'][0]}×{meta['canvas'][1]} · "
           f"{meta['n_elements']} elements · {s.get('turns','?')}턴 · "
           f"fallback {s.get('fallbacks',0)} · {s.get('seconds','?')}s</div>",
           f"<div class='muted'>title: {esc(meta.get('title',''))}</div>"]

    out.append("<h2>GT vs 결과</h2><div class='big'>"
               f"<div><div class='muted'>GT (crello_images_revised)</div>"
               f"<img src='/gt/{did}'></div>"
               f"<div><div class='muted'>final.png</div>"
               f"<img src='/img/{did}/final.png'></div>"
               f"<div><div class='muted'>text bbox "
               f"(<span style='color:#6cf'>■</span> 정상 / "
               f"<span style='color:#f66'>■</span> wrap 의심 · "
               f"<span style='color:#3c8'>■</span> GT)</div>"
               f"<img src='/bbox/{did}'></div></div>")

    if rep.get("rows"):
        trs = "".join(
            f"<tr class='{'bad' if r['bad'] else ''}'><td>{r['index']}</td><td>{r['box_w']}</td>"
            f"<td>{r['gt_w'] if r['gt_w'] is not None else '-'}</td>"
            f"<td>{r['ratio'] if r['ratio'] is not None else '-'}</td>"
            f"<td>{r['lines_text']} → {r['lines_render']}</td>"
            f"<td>{'폭 부족' if r['too_narrow'] else ''}</td>"
            f"<td>{esc(r['font'])} {r['size']}</td>"
            f"<td>{esc(r['text'])}</td></tr>" for r in rep["rows"])
        out.append(f"<h3>텍스트 요소 wrap 점검 "
                   f"(<span class='{'bad' if rep['n_bad'] else 'ok'}'>"
                   f"{rep['n_bad']}/{rep['n_text']} 의심</span>)</h3>"
                   "<table><tr><th>el</th><th>pred w</th><th>GT w</th><th>pred/GT</th>"
                   "<th>줄 수</th><th>비고</th>"
                   f"<th>font</th><th>text</th></tr>{trs}</table>")

    for t in run.turns(did):
        td = os.path.join(d, t)
        plan = _load(os.path.join(td, "planner_plan.json"), {})
        judge = _load(os.path.join(td, "judge.json"), {})
        cmeta = _load(os.path.join(td, "cand_meta.json"), {})
        tp = plan.get("turn_plan", {})
        forced = plan.get("forced")
        out.append(f"<div class='turn'><h2>{t}"
                   f" — group {tp.get('group_id','?')} · {esc(tp.get('role','?'))}"
                   f"{' <span class=bad>[PLANNER FALLBACK]</span>' if forced else ''}</h2>")
        out.append(f"<div><span class='tag'>elements {tp.get('elements')}</span>"
                   f"<span class='tag'>judge: {esc(judge.get('mode'))} → cand {judge.get('chosen')}</span>"
                   f"<span class='tag'>coverage {[c.get('coverage') for c in cmeta.get('candidates',[])]}</span>"
                   f"{'<span class=tag>repairs ' + esc(plan.get('repairs')) + '</span>' if plan.get('repairs') else ''}</div>")
        out.append(_group_elements_html(did, meta, tp.get("elements") or []))
        out.append(f"<div class='plan'><b>layout_instruction</b>\n{esc(tp.get('layout_instruction',''))}</div>")
        r = tp.get("rationale") or {}
        if any(r.values()):
            out.append("<div class='plan muted'>" + "\n".join(
                f"{k}: {esc(v)}" for k, v in r.items() if v) + "</div>")

        cands = []
        k = 0
        while os.path.exists(os.path.join(td, f"cand_{k}.png")):
            cm = (cmeta.get("candidates") or [{}] * (k + 1))[k] if cmeta else {}
            cls = "cand chosen" if judge.get("chosen") == k else "cand"
            raw = _read(os.path.join(td, f"cand_{k}.txt"))[:400]
            cands.append(
                f"<div class='{cls}'><div>cand {k}"
                f"{' <span class=ok>← 선택</span>' if judge.get('chosen')==k else ''}</div>"
                f"<img loading='lazy' src='/img/{did}/{t}/cand_{k}.png?w={CAND_W}'>"
                f"<div class='muted' style='font-size:11px'>coverage {cm.get('coverage','?')}"
                f"{' · filled ' + str(cm.get('filled')) if cm.get('filled') else ''}"
                f"{' · clamped ' + str(len(cm.get('clamped', []))) if cm.get('clamped') else ''}</div>"
                f"<pre>{esc(raw)}</pre></div>")
            k += 1
        out.append(f"<div class='cands'>{''.join(cands)}</div>")
        jraw = _read(os.path.join(td, "judge_raw.txt"))
        if jraw.strip():
            out.append(f"<div class='muted'>judge: <pre>{esc(jraw[:400])}</pre></div>")
        out.append("</div>")
    return page(did, "".join(out))


def _group_elements_html(did, meta, element_ids) -> str:
    """The assets this turn is actually placing -- images as thumbnails, text as its string."""
    texts = meta.get("render_text") or []
    cells = []
    for i in element_ids:
        if i >= len(texts):
            continue
        if texts[i] == "":
            cells.append(
                f"<div class='el'><img loading='lazy' src='/asset/{did}/{i}?w={ELEM_W}'>"
                f"<div class='muted'>el {i}</div></div>")
        else:
            body = html.escape(texts[i]).replace("\n", "<br>")
            cells.append(
                f"<div class='el'><div class='eltext'>{body}</div>"
                f"<div class='muted'>el {i} · text</div></div>")
    return f"<div class='els'>{''.join(cells)}</div>" if cells else ""


def _load(p, default):
    try:
        return json.load(open(p))
    except Exception:
        return default


def _read(p):
    try:
        return open(p, encoding="utf-8").read()
    except Exception:
        return ""


def make_handler(run: Run):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, ctype, body, *, etag=None, immutable=False):
            # An ETag turns the back button into a 304 with no body; `immutable` skips even that
            # round-trip, which is what makes returning to a 367-card index feel instant.
            if etag and self.headers.get("If-None-Match") == etag:
                self.send_response(304)
                self.send_header("ETag", etag)
                self.end_headers()
                return
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            if etag:
                self.send_header("ETag", etag)
                self.send_header("Cache-Control", "public, max-age=31536000, immutable"
                                 if immutable else "no-cache")
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, body):
            # revalidated, not cached: a run that is still being written should still show up
            return self._send(200, "text/html; charset=utf-8", body,
                              etag='W/"%s"' % hashlib.sha1(body).hexdigest()[:16])

        def _send_image_file(self, path, width):
            """The original, or a `?w=` thumb of it. Both are immutable for a given mtime+size."""
            try:
                st = os.stat(path)
            except OSError:
                return self._send(404, "text/plain", b"not found")
            tag = f'"{st.st_mtime_ns:x}-{st.st_size:x}-{width or 0}"'
            if self.headers.get("If-None-Match") == tag:
                return self._send(304, "image/png", b"", etag=tag, immutable=True)
            if width:
                body = run.thumbs.get(path, width)
                if body is not None:
                    return self._send(200, "image/jpeg", body, etag=tag, immutable=True)
            with open(path, "rb") as fh:
                return self._send(200, "image/png", fh.read(), etag=tag, immutable=True)

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            q = urllib.parse.parse_qs(u.query)
            try:
                width = int(q["w"][0]) if q.get("w") else 0
            except ValueError:
                width = 0
            try:
                if u.path == "/":
                    return self._send_html(index_html(run, q.get("sort", ["id"])[0]))
                if u.path.startswith("/d/"):
                    return self._send_html(design_html(run, u.path[3:].strip("/")))
                if u.path.startswith("/bbox/"):
                    body = run.bbox_png(u.path[6:].strip("/"))
                    return self._send(200, "image/png", body, immutable=True,
                                      etag='"%s"' % hashlib.sha1(body).hexdigest()[:16])
                if u.path.startswith("/gt/"):
                    return self._send_image_file(run.gt_path(u.path[4:].strip("/")), width)
                if u.path.startswith("/asset/"):
                    did, _, idx = u.path[7:].strip("/").partition("/")
                    paths = run.meta(did).get("asset_paths") or []
                    i = int(idx)
                    if not (0 <= i < len(paths)):
                        return self._send(404, "text/plain", b"no asset")
                    return self._send_image_file(paths[i], width)
                if u.path.startswith("/img/"):
                    rel = urllib.parse.unquote(u.path[5:])
                    full = os.path.realpath(os.path.join(run.root, rel))
                    if not full.startswith(os.path.realpath(run.root)):
                        return self._send(403, "text/plain", b"nope")
                    return self._send_image_file(full, width)
            except FileNotFoundError:
                return self._send(404, "text/plain", b"not found")
            except Exception as exc:
                import traceback

                traceback.print_exc()
                return self._send(500, "text/plain", str(exc).encode())
            self._send(404, "text/plain", b"not found")

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8610)
    ap.add_argument("--no-thumbs", action="store_true",
                    help="serve full-resolution images everywhere (slow, but exact pixels)")
    ap.add_argument("--no-prewarm", action="store_true",
                    help="build thumbs on demand instead of up front")
    a = ap.parse_args()
    run = Run(a.run)
    run.thumbs.enabled = not a.no_thumbs
    print(f"[viewer] {a.run}: {len(run.ids)} designs -> http://{a.host}:{a.port}/")
    if run.thumbs.enabled and not a.no_prewarm:
        jobs = [(p, GRID_W) for d in run.ids
                for p in (run.gt_path(d), os.path.join(run.dir(d), "final.png"))]
        print(f"[viewer] warming {len(jobs)} grid thumbs in {run.thumbs.dir or 'RAM'}")
        run.thumbs.prewarm(jobs)
    ThreadingHTTPServer((a.host, a.port), make_handler(run)).serve_forever()


if __name__ == "__main__":
    main()

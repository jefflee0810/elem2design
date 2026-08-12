"""Browse the curated GT: every text element's bbox drawn over the render it was curated against.

`{train,test}_curated_final.json` holds the boxes and `/data2/jaeho/crello_images_revised/<id>/
layer_4.png` is that same annotation rendered, so the two are exactly registered -- the PNG is the
canvas size the json declares, 18157/18157 of them. That means no resampling and no server-side
drawing: the page lays an **SVG over the untouched PNG**, sized by `viewBox`, so boxes stay sharp at
any zoom and highlighting one costs nothing. Only stdlib is used, so it runs in any of the envs.

Text elements only (`render_text[i] != ""`). Image elements have boxes too but they are not what
goes wrong -- a text box that is too narrow or too short is what turns into a wrap or a clip.

The filters exist to make those findable in 18k designs rather than to be browsed past:

    oob        box leaves the canvas -- these discretize badly (pos_N cannot encode < 0)
    multiline  text has a hard "\\n" -- where line-count mismatches live
    overlap    two text boxes intersect -- candidates for glyphs colliding

Usage:
    python dataset/src/crello/serve_gt_bbox.py --port 8611
    python dataset/src/crello/serve_gt_bbox.py --split test --port 8612
    # then open http://<host>:8611/
"""
import argparse
import html
import json
import os
import re
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

JSON_PATH = "/home/cvlab19/project/jaeho/elem2design/dataset/dataset/json/{split}_curated_final.json"
IMAGE_ROOT = "/data2/jaeho/crello_images_revised"
RENDER_NAME = "layer_4.png"

CANVAS_RE = re.compile(r"canvas width (\d+)px, canvas height (\d+)px")
OBJ_RE = re.compile(r"\{[^{}]*\}")

# Cycled per text element so a box and its table row share a colour.
PALETTE = ["#00c8ff", "#ff5ca8", "#ffd24a", "#5cffb0", "#c08cff",
           "#ff9a4a", "#4affe6", "#ff6b6b", "#9dff5c", "#6b9dff"]


# --------------------------------------------------------------------------- data
class Design:
    __slots__ = ("did", "w", "h", "texts", "flags")

    def __init__(self, did, w, h, texts):
        self.did, self.w, self.h = did, w, h
        self.texts = texts          # [{"index","text","left","top","width","height","order"}]
        self.flags = set()

    @property
    def n_text(self):
        return len(self.texts)


def _boxes(conversations):
    """index -> box, gathered across every gpt turn (a design is answered over several turns)."""
    out = {}
    for c in conversations:
        if c.get("from") != "gpt":
            continue
        for m in OBJ_RE.findall(c.get("value", "")):
            try:
                o = json.loads(m)
            except ValueError:
                continue
            if isinstance(o, dict) and "index" in o:
                out[o["index"]] = o
    return out


def _rects_overlap(a, b):
    return (a["left"] < b["left"] + b["width"] and b["left"] < a["left"] + a["width"]
            and a["top"] < b["top"] + b["height"] and b["top"] < a["top"] + a["height"])


def load(split, path=None):
    path = path or JSON_PATH.format(split=split)
    with open(path) as fh:
        raw = json.load(fh)

    designs, skipped = [], 0
    for e in raw:
        m = CANVAS_RE.search(e["conversations"][0]["value"])
        if not m:
            skipped += 1
            continue
        w, h = int(m.group(1)), int(m.group(2))
        boxes = _boxes(e["conversations"])
        texts = []
        for i, t in enumerate(e["render_text"]):
            if t == "":
                continue
            b = boxes.get(i)
            if b is None:
                continue
            texts.append({"index": i, "text": t, "order": b.get("order"),
                          "left": b["left"], "top": b["top"],
                          "width": b["width"], "height": b["height"]})
        d = Design(e["id"], w, h, texts)

        for t in texts:
            if t["left"] < 0 or t["top"] < 0 or \
               t["left"] + t["width"] > w or t["top"] + t["height"] > h:
                d.flags.add("oob")
            if "\n" in t["text"]:
                d.flags.add("multiline")
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                if _rects_overlap(texts[i], texts[j]):
                    d.flags.add("overlap")
                    break
            if "overlap" in d.flags:
                break
        designs.append(d)

    print(f"[gtbbox] {split}: {len(designs)} designs, "
          f"{sum(d.n_text for d in designs)} text elements"
          + (f", {skipped} skipped (no canvas size)" if skipped else ""))
    for f in ("oob", "multiline", "overlap"):
        print(f"[gtbbox]   {f:10s} {sum(f in d.flags for d in designs)}")
    return designs


# --------------------------------------------------------------------------- html
CSS = """
*{box-sizing:border-box}
body{margin:0;background:#12141a;color:#e7e9ee;
     font:13px/1.5 -apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif}
a{color:#7fc7ff;text-decoration:none} a:hover{text-decoration:underline}
header{position:sticky;top:0;z-index:20;background:#171a22;border-bottom:1px solid #262b36;
       padding:10px 16px;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
h1{font-size:15px;margin:0;font-weight:600}
.muted{color:#8b94a7}
.pill{background:#222735;border:1px solid #303747;border-radius:11px;padding:1px 9px;font-size:11px}
.pill.on{background:#1d4b6b;border-color:#2f7ba8;color:#cdeaff}
input,select{background:#1c202a;border:1px solid #303747;color:#e7e9ee;border-radius:5px;
             padding:4px 7px;font:inherit;font-size:12px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:14px;padding:16px}
.card{background:#171a22;border:1px solid #262b36;border-radius:8px;padding:8px}
.card .cap{display:flex;justify-content:space-between;gap:8px;margin-top:6px;font-size:11px}

/* the PNG is the canvas size the json declares, so the svg maps 1:1 through viewBox */
.stage{position:relative;line-height:0;background:#0c0e13;border-radius:4px;overflow:hidden}
.stage img{width:100%;height:auto;display:block}
.stage svg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
.stage rect{fill:none;stroke-width:2;vector-effect:non-scaling-stroke}
body.nobox .stage svg{display:none}

.lab{position:absolute;transform:translateY(-100%);font-size:10px;line-height:1.3;padding:0 3px;
     border-radius:2px 2px 0 0;color:#0c0e13;font-weight:700;white-space:nowrap}
body.nobox .lab{display:none}

.wrap{display:flex;gap:18px;padding:16px;align-items:flex-start;flex-wrap:wrap}
.wrap .stage{flex:1 1 520px;max-width:min(1100px,72vw)}
.side{flex:0 0 360px;max-width:100%}
table{border-collapse:collapse;width:100%;font-size:12px}
th,td{border-bottom:1px solid #262b36;padding:5px 6px;text-align:left;vertical-align:top}
th{color:#8b94a7;font-weight:500;font-size:11px}
tr.row:hover{background:#1e2430;cursor:default}
td.sw{width:6px;padding:0}
.txt{white-space:pre-wrap;word-break:break-word;max-width:190px;color:#cfd5e2}
.bad{color:#ff8f8f}
.pg{display:flex;gap:6px;justify-content:center;padding:6px 16px 26px;flex-wrap:wrap}
.pg a,.pg span{padding:3px 9px;border:1px solid #303747;border-radius:5px;background:#1c202a}
.pg .cur{background:#2f7ba8;border-color:#2f7ba8;color:#fff}
"""

JS = """
// Boxes-off is a browsing preference, so it has to outlive navigation.
function applyBoxes(){var v=localStorage.getItem('gtbbox_off')==='1';
  document.body.classList.toggle('nobox',v);
  var c=document.getElementById('boxes'); if(c) c.checked=!v;}
function toggleBoxes(c){localStorage.setItem('gtbbox_off',c.checked?'0':'1');applyBoxes();}
applyBoxes();
document.addEventListener('DOMContentLoaded',function(){
  applyBoxes();
  document.querySelectorAll('tr.row').forEach(function(tr){
    var r=document.querySelector('rect[data-i="'+tr.dataset.i+'"]');
    if(!r) return;
    tr.addEventListener('mouseenter',function(){r.style.strokeWidth=5;r.style.fillOpacity=.14;
                                                r.style.fill=r.getAttribute('stroke')});
    tr.addEventListener('mouseleave',function(){r.style.strokeWidth='';r.style.fill='none'});
  });
});
"""


def page(title, body, *, boxes_toggle=True):
    tog = ("<label class='muted'><input type='checkbox' id='boxes' checked "
           "onchange='toggleBoxes(this)'> 박스</label>") if boxes_toggle else ""
    return ("<!doctype html><meta charset='utf-8'><title>" + html.escape(title) + "</title>"
            "<style>" + CSS + "</style><script>" + JS + "</script>"
            "<body>" + body.replace("<!--TOGGLE-->", tog) + "</body>")


def stage_html(d, *, labels=True):
    """The PNG plus one <rect> per text element, in canvas coordinates via viewBox."""
    rects, labs = [], []
    for n, t in enumerate(d.texts):
        col = PALETTE[n % len(PALETTE)]
        rects.append(f"<rect data-i='{t['index']}' x='{t['left']}' y='{t['top']}' "
                     f"width='{t['width']}' height='{t['height']}' stroke='{col}'/>")
        if labels:
            # % keeps the label at a readable screen size whatever the canvas size is
            labs.append(f"<div class='lab' style='left:{100*t['left']/d.w:.3f}%;"
                        f"top:{100*t['top']/d.h:.3f}%;background:{col}'>{t['index']}</div>")
    return (f"<div class='stage'><img loading='lazy' src='/img/{d.did}' alt=''>"
            f"<svg viewBox='0 0 {d.w} {d.h}' preserveAspectRatio='none'>{''.join(rects)}</svg>"
            f"{''.join(labs)}</div>")


FILTERS = [("all", "전체"), ("oob", "캔버스 밖"), ("multiline", "여러 줄"), ("overlap", "박스 겹침")]


def index_html(designs, *, page_no, per, filt, q, split):
    sel = designs
    if filt != "all":
        sel = [d for d in sel if filt in d.flags]
    if q:
        sel = [d for d in sel if q in d.did]

    pages = max(1, (len(sel) + per - 1) // per)
    page_no = min(max(1, page_no), pages)
    chunk = sel[(page_no - 1) * per: page_no * per]

    def link(f):
        cls = "pill on" if f == filt else "pill"
        n = len(designs) if f == "all" else sum(f in d.flags for d in designs)
        lab = dict(FILTERS)[f]
        qs = urllib.parse.urlencode({"filter": f, "q": q, "per": per})
        return f"<a class='{cls}' href='/?{qs}'>{lab} {n}</a>"

    head = ("<header><h1>curated GT · text bbox</h1>"
            f"<span class='muted'>{split} · {len(sel)}개</span>"
            + " ".join(link(f) for f, _ in FILTERS) +
            "<form style='display:flex;gap:6px' method='get' action='/'>"
            f"<input type='hidden' name='filter' value='{html.escape(filt)}'>"
            f"<input name='q' value='{html.escape(q)}' placeholder='design id' size='24'>"
            f"<select name='per' onchange='this.form.submit()'>"
            + "".join(f"<option{' selected' if per == n else ''}>{n}</option>"
                      for n in (24, 48, 96, 200)) +
            "</select><button>검색</button></form>"
            "<!--TOGGLE--></header>")

    cards = []
    for d in chunk:
        badge = " ".join(f"<span class='pill'>{dict(FILTERS)[f]}</span>"
                         for f, _ in FILTERS[1:] if f in d.flags)
        cards.append(f"<div class='card'><a href='/d/{d.did}'>{stage_html(d)}</a>"
                     f"<div class='cap'><a href='/d/{d.did}'>{d.did[:14]}…</a>"
                     f"<span class='muted'>{d.n_text} text · {d.w}×{d.h}</span></div>"
                     + (f"<div class='cap'>{badge}</div>" if badge else "") + "</div>")

    def pg(i, label=None):
        qs = urllib.parse.urlencode({"filter": filt, "q": q, "per": per, "page": i})
        cls = " class='cur'" if i == page_no else ""
        return f"<a{cls} href='/?{qs}'>{label or i}</a>"

    nav = []
    if pages > 1:
        if page_no > 1:
            nav.append(pg(page_no - 1, "‹"))
        lo, hi = max(1, page_no - 4), min(pages, page_no + 4)
        if lo > 1:
            nav += [pg(1), "<span>…</span>"]
        nav += [pg(i) for i in range(lo, hi + 1)]
        if hi < pages:
            nav += ["<span>…</span>", pg(pages)]
        if page_no < pages:
            nav.append(pg(page_no + 1, "›"))

    body = head + f"<div class='grid'>{''.join(cards)}</div><div class='pg'>{''.join(nav)}</div>"
    return page(f"curated GT bbox · {split}", body)


def design_html(d, split, nxt, prv):
    rows = []
    for n, t in enumerate(d.texts):
        col = PALETTE[n % len(PALETTE)]
        oob = (t["left"] < 0 or t["top"] < 0 or t["left"] + t["width"] > d.w
               or t["top"] + t["height"] > d.h)
        box = (f"{t['left']}, {t['top']} · {t['width']}×{t['height']}")
        rows.append(
            f"<tr class='row' data-i='{t['index']}'>"
            f"<td class='sw' style='background:{col}'></td>"
            f"<td>{t['index']}</td>"
            f"<td class='{'bad' if oob else ''}'>{box}</td>"
            f"<td class='muted'>{t['order'] if t['order'] is not None else '-'}</td>"
            f"<td class='txt'>{html.escape(t['text'])}</td></tr>")

    nav = ((f"<a href='/d/{prv}'>‹ 이전</a> " if prv else "")
           + (f"<a href='/d/{nxt}'>다음 ›</a>" if nxt else ""))
    head = ("<header><h1><a href='/'>← 목록</a></h1>"
            f"<span>{d.did}</span>"
            f"<span class='muted'>{split} · {d.w}×{d.h} · text {d.n_text}개</span>"
            + " ".join(f"<span class='pill'>{dict(FILTERS)[f]}</span>"
                       for f, _ in FILTERS[1:] if f in d.flags)
            + f"<span style='margin-left:auto'>{nav}</span><!--TOGGLE--></header>")

    body = (head + "<div class='wrap'>" + stage_html(d) +
            "<div class='side'><table><tr><th></th><th>idx</th><th>left, top · w×h</th>"
            "<th>order</th><th>text</th></tr>" + "".join(rows) + "</table>"
            f"<p class='muted' style='margin-top:12px'>PNG: {IMAGE_ROOT}/{d.did}/{RENDER_NAME}</p>"
            "</div></div>")
    return page(f"{d.did} · text bbox", body)


# --------------------------------------------------------------------------- server
def make_app(designs, split):
    by_id = {d.did: d for d in designs}
    order = [d.did for d in designs]
    pos = {did: i for i, did in enumerate(order)}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, ctype, payload):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def _html(self, s, code=200):
            self._send(code, "text/html; charset=utf-8", s.encode())

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(u.query)

            def one(k, default=""):
                return qs.get(k, [default])[0]

            try:
                if u.path == "/":
                    try:
                        per = max(1, min(400, int(one("per", "48"))))
                        page_no = int(one("page", "1"))
                    except ValueError:
                        per, page_no = 48, 1
                    filt = one("filter", "all")
                    if filt not in dict(FILTERS):
                        filt = "all"
                    return self._html(index_html(designs, page_no=page_no, per=per,
                                                 filt=filt, q=one("q").strip(), split=split))

                if u.path.startswith("/d/"):
                    did = u.path[3:].strip("/")
                    d = by_id.get(did)
                    if d is None:
                        return self._html("<p>없는 design id</p><p><a href='/'>목록</a></p>", 404)
                    i = pos[did]
                    return self._html(design_html(
                        d, split,
                        order[i + 1] if i + 1 < len(order) else None,
                        order[i - 1] if i > 0 else None))

                if u.path.startswith("/img/"):
                    did = u.path[5:].strip("/")
                    if did not in by_id:                       # only ids we actually serve
                        return self._send(404, "text/plain", b"unknown id")
                    p = os.path.join(IMAGE_ROOT, did, RENDER_NAME)
                    if not os.path.exists(p):
                        return self._send(404, "text/plain", b"no render")
                    with open(p, "rb") as fh:
                        return self._send(200, "image/png", fh.read())

                return self._send(404, "text/plain", b"not found")
            except BrokenPipeError:
                pass
            except Exception as exc:                           # keep the server up
                import traceback
                traceback.print_exc()
                self._html(f"<pre>{html.escape(repr(exc))}</pre>", 500)

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=("train", "test"))
    ap.add_argument("--json", default=None, help="override the curated json path")
    ap.add_argument("--port", type=int, default=8611)
    args = ap.parse_args()

    designs = load(args.split, args.json)

    srv = ThreadingHTTPServer(("0.0.0.0", args.port), make_app(designs, args.split))
    print(f"[gtbbox] http://localhost:{args.port}/")
    srv.serve_forever()


if __name__ == "__main__":
    main()

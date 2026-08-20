"""Four ablation runs, the same design side by side.

`serve_results.py` shows one run in depth. This answers the other question -- what did changing the
setting actually do to this design? -- by putting the settings in columns and the designs in rows,
with the GT first so the eye has something to measure against.

It reuses serve_results' Run and Thumbs: the thumbnail cache is keyed by (path, mtime, size) and
persists on disk, which is what makes paging through a hundred designs across four runs bearable.

    python PIPELINE_NEW/serve_compare.py \
        --run /data/.../qwen3_vl_pixle_intra_group_H_fix_wrap_retrieve_1st_temp_1.0=temp 1.0 \
        --run /data/.../qwen3_vl_pixle_intra_group_H_fix_wrap_retrieve_1st_temp_1.3=temp 1.3

A bare --run with no `=label` is labelled from the directory's trailing name.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import serve_results as SR  # noqa: E402

CSS = """
:root{--bg:#faf9f7;--fg:#1b1a17;--muted:#6f675c;--line:#e3ded5;--card:#fff;--accent:#9a5b2d}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){
 --bg:#151410;--fg:#eae5db;--muted:#9a9284;--line:#302c25;--card:#1f1d18;--accent:#d99b62}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 ui-sans-serif,system-ui,sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--bg);border-bottom:1px solid var(--line);
 padding:10px 16px;display:flex;gap:14px;align-items:baseline;flex-wrap:wrap}
h1{font-size:15px;margin:0;letter-spacing:-.01em}
a{color:var(--accent)}
.muted{color:var(--muted);font-size:12px}
main{padding:14px 16px 60px}
.row{display:grid;gap:10px;margin-bottom:18px;align-items:start;
 grid-template-columns:repeat(var(--cols),minmax(0,1fr))}
.cell{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:7px}
.cell img{width:100%;height:auto;display:block;border-radius:4px;background:#fff}
.cap{font-size:11px;color:var(--muted);margin-top:5px;display:flex;justify-content:space-between;
 gap:6px}
.id{font:11px ui-monospace,Menlo,monospace;color:var(--accent);text-decoration:none}
.bar{display:flex;gap:6px;align-items:baseline;margin:0 0 6px}
.warn{color:#c0392b}
table{border-collapse:collapse;font-size:12px;margin-top:6px}
td,th{border-bottom:1px solid var(--line);padding:3px 9px 3px 0;text-align:left}
"""


def esc(x):
    return html.escape(str(x), quote=True)


class Compare:
    def __init__(self, specs: list[tuple[str, str]], thumbs=True):
        self.runs, self.labels = [], []
        for root, label in specs:
            r = SR.Run(root)
            r.thumbs.enabled = thumbs
            self.runs.append(r)
            self.labels.append(label)
        # a design is comparable only where every run produced it
        sets = [set(r.ids) for r in self.runs]
        self.ids = sorted(set.intersection(*sets), key=self.runs[0].sample_no)
        self.only = [sorted(s - set(self.ids)) for s in sets]

    def final(self, run, did):
        p = os.path.join(run.root, did, "final.png")
        return p if os.path.exists(p) else None

    def turn_pngs(self, run, did):
        d = os.path.join(run.root, did)
        if not os.path.isdir(d):
            return []
        out = []
        for t in sorted(x for x in os.listdir(d) if x.startswith("turn_")):
            p = os.path.join(d, t, "canvas.png")
            if os.path.exists(p):
                out.append((t, p))
        return out

    def summary(self, run, did):
        return run.summary.get(run.design_id(did), {})


def img(path, width=340):
    q = urllib.parse.quote(path)
    return f"<img loading='lazy' src='/img?p={q}&w={width}'>"


def index_html(cmp: Compare, start: int, count: int) -> bytes:
    cols = len(cmp.runs) + 1
    heads = "".join(f"<div class='cell muted'><b>{esc(l)}</b></div>" for l in cmp.labels)
    rows = [f"<div class='row' style='--cols:{cols}'>"
            f"<div class='cell muted'><b>GT</b></div>{heads}</div>"]

    for did in cmp.ids[start:start + count]:
        cells = [f"<div class='cell'>{img(cmp.runs[0].gt_path(did))}"
                 f"<div class='cap'><a class='id' href='/design?d={urllib.parse.quote(did)}'>"
                 f"{esc(did)}</a></div></div>"]
        for run, label in zip(cmp.runs, cmp.labels):
            p = cmp.final(run, did)
            s = cmp.summary(run, did)
            miss = len(s.get("unassigned") or [])
            note = f"{s.get('turns', '?')} turns"
            if miss:
                note += f" · <span class='warn'>{miss} missing</span>"
            cells.append(f"<div class='cell'>{img(p) if p else '<div class=muted>no final</div>'}"
                         f"<div class='cap'><span>{note}</span>"
                         f"<span>{s.get('seconds', 0):.0f}s</span></div></div>")
        rows.append(f"<div class='row' style='--cols:{cols}'>{''.join(cells)}</div>")

    nav = []
    if start:
        nav.append(f"<a href='/?start={max(0, start - count)}&n={count}'>← 이전</a>")
    if start + count < len(cmp.ids):
        nav.append(f"<a href='/?start={start + count}&n={count}'>다음 →</a>")

    extra = ""
    for label, only in zip(cmp.labels, cmp.only):
        if only:
            extra += (f"<div class='muted warn'>{esc(label)}에만 있는 디자인 {len(only)}개 "
                      f"(비교에서 제외)</div>")

    return page(
        f"<h1>ablation 비교</h1>"
        f"<span class='muted'>{len(cmp.ids)}개 디자인 · {start + 1}–"
        f"{min(start + count, len(cmp.ids))} · {' | '.join(nav)}</span>",
        extra + "".join(rows))


def design_html(cmp: Compare, did: str) -> bytes:
    cols = len(cmp.runs) + 1
    head = (f"<h1>{esc(did)}</h1>"
            f"<a class='muted' href='/'>← 목록</a>")

    body = [f"<div class='row' style='--cols:{cols}'>"
            f"<div class='cell'>{img(cmp.runs[0].gt_path(did), 420)}"
            f"<div class='cap'>GT</div></div>"]
    for run, label in zip(cmp.runs, cmp.labels):
        p = cmp.final(run, did)
        body.append(f"<div class='cell'>{img(p, 420) if p else ''}"
                    f"<div class='cap'>{esc(label)}</div></div>")
    body.append("</div>")

    # per-turn, one row per turn so the divergence point is visible
    depth = max(len(cmp.turn_pngs(r, did)) for r in cmp.runs)
    if depth:
        body.append("<h2 class='muted'>turn 별</h2>")
        for i in range(depth):
            cells = [f"<div class='cell muted'>turn {i:02d}</div>"]
            for run in cmp.runs:
                ts = cmp.turn_pngs(run, did)
                if i < len(ts):
                    name, p = ts[i]
                    plan = os.path.join(run.root, did, name, "planner_plan.json")
                    role = ""
                    if os.path.exists(plan):
                        tp = (json.load(open(plan)).get("turn_plan") or {})
                        role = f"{tp.get('role', '')} {tp.get('elements', '')}"
                    cells.append(f"<div class='cell'>{img(p, 300)}"
                                 f"<div class='cap'>{esc(role)}</div></div>")
                else:
                    cells.append("<div class='cell muted'>—</div>")
            body.append(f"<div class='row' style='--cols:{cols}'>{''.join(cells)}</div>")

    rows = ""
    for run, label in zip(cmp.runs, cmp.labels):
        s = cmp.summary(run, did)
        rows += (f"<tr><td>{esc(label)}</td><td>{s.get('turns', '?')}</td>"
                 f"<td>{s.get('assigned', '?')}/{s.get('n_elements', '?')}</td>"
                 f"<td>{s.get('fallbacks', 0)}</td><td>{s.get('seconds', 0):.0f}s</td></tr>")
    body.append(f"<table><tr><th>setting</th><th>turns</th><th>assigned</th>"
                f"<th>fallbacks</th><th>time</th></tr>{rows}</table>")
    return page(head, "".join(body))


def page(header: str, body: str) -> bytes:
    return (f"<!doctype html><meta charset='utf-8'><title>ablation 비교</title>"
            f"<style>{CSS}</style><header>{header}</header><main>{body}</main>").encode()


def make_handler(cmp: Compare):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, ctype, body):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "public, max-age=3600")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            q = urllib.parse.parse_qs(u.query)
            if u.path == "/":
                start = int((q.get("start") or ["0"])[0])
                n = int((q.get("n") or ["12"])[0])
                return self._send(200, "text/html; charset=utf-8", index_html(cmp, start, n))
            if u.path == "/design":
                did = (q.get("d") or [""])[0]
                if did not in cmp.ids:
                    return self._send(404, "text/plain", b"unknown design")
                return self._send(200, "text/html; charset=utf-8", design_html(cmp, did))
            if u.path == "/img":
                p = (q.get("p") or [""])[0]
                w = int((q.get("w") or ["340"])[0])
                if not p or not os.path.exists(p):
                    return self._send(404, "text/plain", b"no image")
                body = cmp.runs[0].thumbs.get(p, w)
                if body is not None:
                    return self._send(200, "image/jpeg", body)
                with open(p, "rb") as fh:
                    return self._send(200, "image/png", fh.read())
            return self._send(404, "text/plain", b"not found")

    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True,
                    help="run directory, optionally as PATH=label; repeat for each setting")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8640)
    ap.add_argument("--no-thumbs", action="store_true")
    a = ap.parse_args()

    specs = []
    for spec in a.run:
        path, _, label = spec.partition("=")
        path = path.rstrip("/")
        specs.append((path, label or os.path.basename(path).split("retrieve_1st_")[-1]))

    cmp = Compare(specs, thumbs=not a.no_thumbs)
    print(f"[compare] {len(cmp.ids)} designs common to all {len(specs)} runs")
    for (path, label), only in zip(specs, cmp.only):
        print(f"  {label:24s} {path}" + (f"   (+{len(only)} not shared)" if only else ""))
    print(f"[compare] http://{a.host}:{a.port}/")
    ThreadingHTTPServer((a.host, a.port), make_handler(cmp)).serve_forever()


if __name__ == "__main__":
    main()

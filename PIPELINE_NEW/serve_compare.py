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
.tag{display:inline-block;background:var(--card);border:1px solid var(--line);border-radius:4px;
 padding:1px 7px;margin:0 5px 5px 0;font-size:11px;color:var(--muted)}
.plan{white-space:pre-wrap;background:var(--card);border:1px solid var(--line);border-radius:6px;
 padding:8px 10px;margin:8px 0;font-size:12px}
.cands{display:grid;gap:10px;grid-template-columns:repeat(auto-fill,minmax(200px,1fr))}
.cand{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:7px}
.cand.chosen{border-color:var(--accent);box-shadow:0 0 0 1px var(--accent)}
.cand img{width:100%;height:auto;border-radius:4px;background:#fff}
.cand pre{white-space:pre-wrap;word-break:break-all;font-size:10px;color:var(--muted);
 max-height:150px;overflow:auto;margin:5px 0 0}
.ok{color:#3c8}
.els{display:flex;flex-wrap:wrap;gap:6px;margin:6px 0}
.els img{height:44px;width:auto;border:1px solid var(--line);border-radius:3px;background:#fff}
.els .txt{font-size:11px;border:1px solid var(--line);border-radius:3px;padding:3px 6px;
 max-width:220px;color:var(--muted)}
a.turnlink{text-decoration:none;color:inherit;display:block;cursor:pointer}
.refs{display:flex;flex-wrap:wrap;gap:8px;margin:6px 0 14px}
.ref{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:5px}
.ref img{display:block;border-radius:3px;background:#fff}
.turn{border-top:1px solid var(--line);padding-top:12px;margin-top:20px}
.turn h2{font-size:14px;margin:0 0 7px}
a.turnlink:hover img{outline:2px solid var(--accent)}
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

    def references(self, run, did):
        """(design id, render) for the Top-5 this run retrieved -- the retrieval ablation's whole
        point is that these differ between settings, so they are read per run, not once."""
        meta = SR._load(os.path.join(run.root, did, "meta.json"), {})
        ids = meta.get("reference_ids") or []
        paths = meta.get("reference_paths") or []
        return [(rid, p) for rid, p in zip(ids, paths) if p and os.path.exists(p)]

    def canvas_before(self, run, did, t):
        """The canvas this turn started from -- the previous turn's committed one."""
        ts = [n for n, _p in self.turn_pngs(run, did)]
        if t in ts:
            i = ts.index(t)
            if i:
                return os.path.join(run.root, did, ts[i - 1], "canvas.png")
        return None


def refs_html(cmp: Compare, i: int, did: str, width: int = 150) -> str:
    """The references one setting was given, in retrieval rank order."""
    refs = cmp.references(cmp.runs[i], did)
    if not refs:
        return "<div class='muted'>references 없음</div>"
    cells = "".join(
        f"<div class='ref'>{img(p, width)}"
        f"<div class='cap'><span>#{k + 1}</span><span class='id'>{esc(rid[:8])}</span></div></div>"
        for k, (rid, p) in enumerate(refs))
    return f"<div class='refs'>{cells}</div>"


def img(path, width=340):
    q = urllib.parse.quote(path)
    return f"<img loading='lazy' src='/img?p={q}&w={width}'>"


def index_html(cmp: Compare, start: int, count: int) -> bytes:
    cols = len(cmp.runs) + 1
    heads = "".join(f"<div class='cell muted'><b>{esc(l)}</b></div>" for l in cmp.labels)
    rows = [f"<div class='row' style='--cols:{cols}'>"
            f"<div class='cell muted'><b>GT</b></div>{heads}</div>"]

    for did in cmp.ids[start:start + count]:
        href = f"/design?d={urllib.parse.quote(did)}"
        cells = [f"<div class='cell'><a class='turnlink' href='{href}'>"
                 f"{img(cmp.runs[0].gt_path(did))}</a>"
                 f"<div class='cap'><a class='id' href='{href}'>{esc(did)}</a></div></div>"]
        for run, label in zip(cmp.runs, cmp.labels):
            p = cmp.final(run, did)
            s = cmp.summary(run, did)
            miss = len(s.get("unassigned") or [])
            note = f"{s.get('turns', '?')} turns"
            if miss:
                note += f" · <span class='warn'>{miss} missing</span>"
            shot = img(p) if p else "<div class='muted'>no final</div>"
            # a setting's own picture opens that setting in full; the GT cell opens the comparison
            one = f"/run?r={cmp.runs.index(run)}&d={urllib.parse.quote(did)}"
            cells.append(f"<div class='cell'><a class='turnlink' href='{one}'>{shot}</a>"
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
    for i, (run, label) in enumerate(zip(cmp.runs, cmp.labels)):
        p = cmp.final(run, did)
        ts = cmp.turn_pngs(run, did)
        shot = img(p, 420) if p else ""
        if ts:                       # open this setting end to end
            shot = (f"<a class='turnlink' href='/run?r={i}&d={urllib.parse.quote(did)}'>"
                    f"{shot}</a>")
        body.append(f"<div class='cell'>{shot}<div class='cap'>{esc(label)}</div></div>")
    body.append("</div>")
    body.append("<div class='muted'>final 을 클릭하면 그 설정 전체가, "
                "아래 turn 을 클릭하면 그 turn 만 열린다.</div>")

    # the retrieval settings differ precisely here, so the sets go side by side under the finals
    seen: dict[tuple, str] = {}
    ref_rows = []
    for i, label in enumerate(cmp.labels):
        key = tuple(rid for rid, _p in cmp.references(cmp.runs[i], did))
        same_as = seen.get(key)
        if same_as:
            ref_rows.append(f"<div class='muted'><b>{esc(label)}</b> — "
                            f"{esc(same_as)} 와 동일한 reference</div>")
            continue
        seen[key] = label
        ref_rows.append(f"<div class='muted'><b>{esc(label)}</b></div>"
                        f"{refs_html(cmp, i, did, 130)}")
    body.append(f"<h2 class='muted'>retrieval reference Top-5</h2>{''.join(ref_rows)}")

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
                    href = (f"/turn?r={cmp.runs.index(run)}&d={urllib.parse.quote(did)}"
                            f"&t={name}")
                    cells.append(f"<div class='cell'><a class='turnlink' href='{href}'>"
                                 f"{img(p, 300)}</a>"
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


def turn_block(cmp: Compare, i: int, did: str, t: str) -> str:
    """One turn of one run: the plan it was given, what it placed, and what the judge did with it.

    This is the unit both the single-turn page and the whole-run page are made of -- reading a
    setting end to end is the same thing as reading its turns in order.
    """
    run = cmp.runs[i]
    td = os.path.join(run.root, did, t)
    plan = SR._load(os.path.join(td, "planner_plan.json"), {})
    judge = SR._load(os.path.join(td, "judge.json"), {})
    cmeta = SR._load(os.path.join(td, "cand_meta.json"), {})
    meta = SR._load(os.path.join(run.root, did, "meta.json"), {})
    tp = plan.get("turn_plan", {}) or {}

    out = [f"<h2>{esc(t)} · group {tp.get('group_id', '?')} · {esc(tp.get('role', '?'))}</h2>",
           f"<div><span class='tag'>elements {tp.get('elements')}</span>"
           f"<span class='tag'>judge: {esc(judge.get('mode'))} → cand {judge.get('chosen')}</span>"
           + (f"<span class='tag'>repairs {esc(plan.get('repairs'))}</span>"
              if plan.get("repairs") else "")
           + ("<span class='tag' style='color:#c0392b'>PLANNER FALLBACK</span>"
              if plan.get("forced") else "") + "</div>"]

    # what this turn is placing: artwork for image elements, the string for text ones
    paths = meta.get("asset_paths") or []
    texts = meta.get("render_text") or []
    els = []
    for idx in (tp.get("elements") or []):
        txt = texts[idx] if idx < len(texts) else ""
        if txt:
            els.append(f"<div class='txt'>{idx}: {esc(txt[:60])}</div>")
        elif idx < len(paths) and paths[idx] and os.path.exists(paths[idx]):
            els.append(img(paths[idx], 120))
    if els:
        out.append(f"<div class='els'>{''.join(els)}</div>")

    out.append(f"<div class='plan'><b>layout_instruction</b>\n"
               f"{esc(tp.get('layout_instruction', ''))}</div>")
    r = tp.get("rationale") or {}
    if any(r.values()):
        out.append("<div class='plan muted'>"
                   + "\n".join(f"{k}: {esc(v)}" for k, v in r.items() if v) + "</div>")

    before = cmp.canvas_before(run, did, t)
    committed = os.path.join(td, "canvas.png")
    shots = []
    if before:
        shots.append(f"<div class='cand'><div>이전 캔버스</div>{img(before, 240)}</div>")
    if os.path.exists(committed):
        shots.append(f"<div class='cand chosen'><div>이 turn 확정</div>"
                     f"{img(committed, 240)}</div>")
    if shots:
        out.append(f"<div class='cands'>{''.join(shots)}</div>")

    cands, k = [], 0
    while os.path.exists(os.path.join(td, f"cand_{k}.png")):
        cm = cmeta.get("candidates") or []
        cm = cm[k] if k < len(cm) else {}
        chosen = judge.get("chosen") == k
        raw = SR._read(os.path.join(td, f"cand_{k}.txt"))[:500]
        cands.append(
            f"<div class='{'cand chosen' if chosen else 'cand'}'>"
            f"<div>cand {k}{' <span class=ok>← 선택</span>' if chosen else ''}</div>"
            f"{img(os.path.join(td, f'cand_{k}.png'), 240)}"
            f"<div class='muted' style='font-size:11px'>coverage {cm.get('coverage', '?')}"
            + (f" · filled {cm.get('filled')}" if cm.get("filled") else "")
            + (f" · clamped {len(cm.get('clamped', []))}" if cm.get("clamped") else "")
            + f"</div><pre>{esc(raw)}</pre></div>")
        k += 1
    if cands:
        out.append(f"<div class='cands'>{''.join(cands)}</div>")

    jraw = SR._read(os.path.join(td, "judge_raw.txt"))
    if jraw.strip():
        out.append(f"<div class='plan muted'><b>judge</b>\n{esc(jraw[:1200])}</div>")
    return f"<div class='turn'>{''.join(out)}</div>"


def run_html(cmp: Compare, i: int, did: str) -> bytes:
    """One setting, this design, end to end -- every turn with its plan, candidates and judge."""
    run, label = cmp.runs[i], cmp.labels[i]
    s = cmp.summary(run, did)
    others = " ".join(
        f"<a class='tag' href='/run?r={j}&d={urllib.parse.quote(did)}'>{esc(l)}</a>"
        for j, l in enumerate(cmp.labels) if j != i)

    head = (f"<h1>{esc(label)}</h1>"
            f"<span class='muted'>{esc(did)} · {s.get('turns', '?')}턴 · "
            f"{s.get('assigned', '?')}/{s.get('n_elements', '?')} 배치 · "
            f"fallback {s.get('fallbacks', 0)} · {s.get('seconds', 0):.0f}s</span>"
            f"<a class='muted' href='/design?d={urllib.parse.quote(did)}'>4개 설정 비교 →</a>"
            f"<a class='muted' href='/'>목록</a>")

    final = cmp.final(run, did)
    body = [f"<div class='row' style='--cols:2'>"
            f"<div class='cell'>{img(cmp.runs[0].gt_path(did), 420)}"
            f"<div class='cap'>GT</div></div>"
            f"<div class='cell'>{img(final, 420) if final else ''}"
            f"<div class='cap'>final</div></div></div>",
            f"<div class='muted'>같은 디자인, 다른 설정: {others}</div>",
            f"<h2 class='muted'>이 설정이 받은 reference Top-5</h2>{refs_html(cmp, i, did)}"]
    for t, _p in cmp.turn_pngs(run, did):
        body.append(turn_block(cmp, i, did, t))
    return page(head, "".join(body))


def turn_html(cmp: Compare, i: int, did: str, t: str) -> bytes:
    """A single turn, with the same turn under the other settings one click away."""
    label = cmp.labels[i]
    head = (f"<h1>{esc(t)} · {esc(label)}</h1>"
            f"<a class='muted' href='/run?r={i}&d={urllib.parse.quote(did)}'>"
            f"← 이 설정 전체</a>"
            f"<a class='muted' href='/design?d={urllib.parse.quote(did)}'>4개 설정 비교</a>")
    others = " ".join(
        f"<a class='tag' href='/turn?r={j}&d={urllib.parse.quote(did)}&t={t}'>{esc(l)}</a>"
        for j, l in enumerate(cmp.labels) if j != i)
    return page(head, turn_block(cmp, i, did, t)
                + f"<h2 class='muted'>이 설정이 받은 reference Top-5</h2>"
                + refs_html(cmp, i, did, 130)
                + f"<h2 class='muted'>같은 turn, 다른 설정</h2><div>{others}</div>")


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
            if u.path == "/run":
                did = (q.get("d") or [""])[0]
                try:
                    i = int((q.get("r") or ["0"])[0])
                except ValueError:
                    i = -1
                if did not in cmp.ids or not (0 <= i < len(cmp.runs)):
                    return self._send(404, "text/plain", b"unknown run")
                return self._send(200, "text/html; charset=utf-8", run_html(cmp, i, did))
            if u.path == "/turn":
                did = (q.get("d") or [""])[0]
                t = (q.get("t") or [""])[0]
                try:
                    i = int((q.get("r") or ["0"])[0])
                except ValueError:
                    i = -1
                if did not in cmp.ids or not (0 <= i < len(cmp.runs)):
                    return self._send(404, "text/plain", b"unknown turn")
                return self._send(200, "text/html; charset=utf-8", turn_html(cmp, i, did, t))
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

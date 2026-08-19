"""Edit a judge prompt in the browser, run it on one case, see the answer and the render.

    python JUDGE_DEBUG/serve_judge_debug.py --port 8620

Left: the prompt, editable, with a Save button that writes it back to JUDGE_DEBUG/prompts.
Right: the candidates for the selected case, the judge's reply, and -- if it edited anything --
the re-render beside the candidate it started from.

The point is the loop: change a sentence, hit Run, look at the picture. Nothing is regenerated
except the one API call, so a turn takes as long as the model does and nothing else.

Batch comparisons belong in judge_debug.py; this is for the case-by-case iteration that comes
before deciding what to measure.
"""
from __future__ import annotations

import argparse
import html
import io
import json
import os
import sys
import threading
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import renderer_env  # noqa: E402,F401  -- pin flags before opencole is imported

import actions  # noqa: E402
import backends  # noqa: E402
import cases as cases_mod  # noqa: E402
import judge_debug  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPT_DIR = os.path.join(HERE, "prompts")
LOCK = threading.Lock()

CSS = """
*{box-sizing:border-box}
body{background:#141416;color:#ddd;font:13px/1.55 -apple-system,system-ui,sans-serif;margin:0}
a{color:#6cf;text-decoration:none} a:hover{text-decoration:underline}
.wrap{display:grid;grid-template-columns:minmax(420px,42%) 1fr;gap:0;height:100vh}
.pane{overflow:auto;padding:14px}
.left{border-right:1px solid #2a2a30;background:#171719}
h1{font-size:15px;margin:0 0 10px;color:#fff}
h2{font-size:13px;margin:16px 0 6px;color:#fff}
label{display:block;font-size:11px;color:#999;margin:8px 0 3px}
select,input,textarea,button{background:#232329;color:#ddd;border:1px solid #3a3a42;
  border-radius:4px;padding:6px 8px;font:inherit}
textarea{width:100%;height:52vh;font:11px/1.5 ui-monospace,Menlo,monospace;resize:vertical}
button{cursor:pointer;background:#2a4;border-color:#2a4;color:#04210c;font-weight:600}
button.alt{background:#2a2a33;border-color:#3a3a42;color:#ddd;font-weight:400}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:8px 0}
.grid{display:flex;gap:10px;flex-wrap:wrap}
.cand{background:#1e1e22;border-radius:6px;padding:8px;width:240px}
.cand img{width:100%;background:#fff;border-radius:3px}
.chosen{outline:3px solid #2d7}
.muted{color:#999} .bad{color:#f66} .ok{color:#7d7}
pre{background:#232329;padding:8px;border-radius:4px;overflow-x:auto;font-size:11px;
  white-space:pre-wrap;word-break:break-word;margin:6px 0}
.big{display:flex;gap:14px;flex-wrap:wrap;margin:8px 0}
.big figure{margin:0} .big img{max-width:38vw;max-height:60vh;background:#fff;border-radius:4px}
figcaption{font-size:11px;color:#999;margin-top:3px}
table{border-collapse:collapse;margin:6px 0} td,th{border:1px solid #333;padding:3px 7px;font-size:12px}
.spin{display:none} .busy .spin{display:inline}
"""

JS = """
async function run(save) {
  const body = new URLSearchParams({
    run: RUN, dirname: sel('case').value.split('|')[0], turn: sel('case').value.split('|')[1],
    prompt: document.getElementById('prompt').value,
    prompt_name: sel('prompt_name').value,
    backend: sel('backend').value, model: document.getElementById('model').value,
    vllm_url: document.getElementById('vllm_url').value,
    temperature: document.getElementById('temperature').value,
    max_tokens: document.getElementById('max_tokens').value,
    retry: document.getElementById('retry').checked ? '1' : '',
    retry_n: document.getElementById('retry_n').value,
    retry_temperature: document.getElementById('retry_temperature').value,
    save: save ? '1' : '',
  });
  document.body.classList.add('busy');
  document.getElementById('result').innerHTML = '<p class="muted">running…</p>';
  try {
    const r = await fetch('/run', {method: 'POST', body});
    document.getElementById('result').innerHTML = await r.text();
  } catch (e) {
    document.getElementById('result').innerHTML = '<p class="bad">' + e + '</p>';
  }
  document.body.classList.remove('busy');
}
function sel(id) { return document.getElementById(id); }
function onBackend() {
  // the vLLM URL is meaningless for the hosted API, and the model must be named explicitly
  const openai = sel('backend').value === 'openai';
  sel('vllm_url').disabled = openai;
  sel('model').placeholder = openai ? 'model, e.g. gpt-5' : 'model (blank = served)';
  if (openai && !sel('model').value) sel('model').value = 'gpt-5';
  // reasoning models accept only the default temperature; the backend drops it on rejection
  // and retries anyway, but starting at 1 saves a wasted round trip
  if (openai && sel('temperature').value === '0.0') sel('temperature').value = '1.0';
}
async function loadPrompt() {
  const r = await fetch('/prompt?name=' + encodeURIComponent(sel('prompt_name').value));
  document.getElementById('prompt').value = await r.text();
}
"""


def esc(x):
    return html.escape(str(x))


class State:
    def __init__(self, run, out, openai_key=None, limit=0, retry_gpu=None, retry_model=None):
        self.run = run
        self.out = out
        # falls back to OPENAI_API_KEY inside the backend when this is None
        self.openai_key = openai_key
        self.limit = limit                  # 0 = every judged turn in the run
        self.retry_gpu = retry_gpu          # None = the retry button is unavailable
        self.retry_model = retry_model      # None = predictor_session.DEFAULT_MODEL
        self._retry = None
        self.case_list = []
        self.n_designs = 0
        self.reload_cases()

    def retry_runner(self):
        """Built on first use -- most sessions never ask for a retry, and it costs a GPU."""
        if self._retry is None:
            if self.retry_gpu is None:
                raise RuntimeError("start the server with --retry-gpu N to re-run the predictor")
            import retry as retry_mod
            print(f"[retry] loading the predictor on GPU {self.retry_gpu} (once)")
            self._retry = retry_mod.RetryRunner(gpu=str(self.retry_gpu),
                                                model_path=self.retry_model)
        return self._retry

    def reload_cases(self):
        # Every judged turn, listed cheaply -- see cases.list_cases for why not iter_cases.
        self.case_list = cases_mod.list_cases(self.run)
        if self.limit:
            self.case_list = self.case_list[: self.limit]
        self.n_designs = len({d for d, _t, _n, _c in self.case_list})


def prompt_files():
    return sorted(f for f in os.listdir(PROMPT_DIR) if f.endswith(".txt"))


def page(state: State, sel_case: str | None) -> bytes:
    opts = "".join(
        f"<option value='{esc(d)}|{esc(t)}'{' selected' if f'{d}|{t}' == sel_case else ''}>"
        f"{esc(d)} / {esc(t)}  ({n} cand, run chose {c})</option>"
        for d, t, n, c in state.case_list)
    popts = "".join(f"<option>{esc(p)}</option>" for p in prompt_files())
    retry_attr = "" if state.retry_gpu is not None else "disabled"
    retry_note = (f"retry runs the predictor on GPU {state.retry_gpu}; the first one loads the "
                  f"model (~1 min)" if state.retry_gpu is not None
                  else "start with --retry-gpu N to enable the predictor re-run")
    first = prompt_files()[0] if prompt_files() else ""
    text = open(os.path.join(PROMPT_DIR, first), encoding="utf-8").read() if first else ""
    body = f"""
<div class='wrap'>
  <div class='pane left'>
    <h1>judge prompt lab <span class='muted'>{esc(os.path.basename(state.run))}</span></h1>
    <p class='muted' style='font-size:11px;margin:0 0 6px'>{len(state.case_list)} cases from
      {state.n_designs} designs{" · capped by --limit" if state.limit else ""}</p>
    <label>case</label>
    <select id='case' style='width:100%'>{opts}</select>
    <label>prompt file</label>
    <div class='row'>
      <select id='prompt_name' onchange='loadPrompt()' style='flex:1'>{popts}</select>
      <button class='alt' onclick='loadPrompt()'>reload</button>
    </div>
    <textarea id='prompt' spellcheck='false'>{esc(text)}</textarea>
    <div class='row'>
      <select id='backend' onchange='onBackend()'>
        <option value='vllm'>vllm</option><option value='openai'>openai</option></select>
      <input id='model' placeholder='model (blank = served)' style='flex:1'>
      <input id='temperature' value='0.0' size='4' title='temperature'>
      <input id='max_tokens' value='1024' size='6' title='max tokens'>
    </div>
    <div class='row'>
      <input id='vllm_url' value='http://127.0.0.1:18011' style='flex:1'>
      <button onclick='run(false)'>Run <span class='spin'>…</span></button>
      <button class='alt' onclick='run(true)'>Save + Run</button>
    </div>
    <div class='row'>
      <label style='margin:0'><input type='checkbox' id='retry' {retry_attr}>
        re-run the predictor on retry_with_feedback</label>
      <input id='retry_n' value='5' size='3' title='candidates to resample'>
      <input id='retry_temperature' value='1.0' size='4' title='predictor temperature'>
    </div>
    <p class='muted' style='font-size:11px;margin:2px 0'>{retry_note}</p>
    <p class='muted' style='font-size:11px'>slots: $canvas_width $canvas_height $current_group
      $target_group_elements $candidate_block $candidate_elements $accepted_elements
      $previous_canvas_block $group_assets_block $n_candidates $max_candidate</p>
    <p class='muted' style='font-size:11px'>openai 를 고르면 모델 이름을 직접 넣는다(gpt-5 등).
      키는 <code>OPENAI_API_KEY</code> 또는 실행 시 <code>--openai-key</code>.</p>
  </div>
  <div class='pane'><div id='result'><p class='muted'>pick a case and hit Run.</p></div></div>
</div>
<script>const RUN = {json.dumps(state.run)};{JS}</script>"""
    return (f"<!doctype html><meta charset='utf-8'><title>judge prompt lab</title>"
            f"<style>{CSS}</style>{body}").encode("utf-8")


def result_html(case, row, decision, prompt_text, edited_png, base_png) -> str:
    cands = "".join(
        f"<div class='cand{' chosen' if c.k == row['choice'] else ''}'>"
        f"<div>cand {c.k}{' <span class=ok>← judge</span>' if c.k == row['choice'] else ''}"
        f"{' <span class=muted>(run)</span>' if c.k == case.original_choice else ''}</div>"
        f"<img src='/img?p={urllib.parse.quote(c.png)}'>"
        f"<pre>{esc(c.text[:280])}</pre></div>"
        for c in case.candidates)

    edits = ""
    if decision["edits"]:
        rows = "".join(
            f"<tr><td>{esc(a.get('index'))}</td><td>{esc(a.get('skipped') or '')}</td>"
            f"<td>{esc(json.dumps(a.get('changed') or {}, ensure_ascii=False))}</td></tr>"
            for a in row["edits_applied"])
        edits = (f"<h2>edits</h2><table><tr><th>index</th><th>skipped</th><th>changed</th></tr>"
                 f"{rows}</table>")

    compare = ""
    if edited_png:
        shots = [(base_png, f"candidate {row['choice']} as predicted"),
                 (edited_png, "after the edits, as the predictor will see it (group order)")]
        # A z move across a turn boundary cannot be expressed in group-local ranks, so the two
        # pictures differ and the judge should be shown both rather than only the flattened one.
        if row.get("edited_global_png"):
            shots.append((row["edited_global_png"], "what the judge asked for (global order)"))
        compare = ("<h2>before / after the edit</h2><div class='big'>" + "".join(
            f"<figure><img src='/img?p={urllib.parse.quote(png)}'>"
            f"<figcaption>{esc(cap)}</figcaption></figure>" for png, cap in shots) + "</div>")

    zo = ""
    if row.get("zorder"):
        z = row["zorder"]
        rows = "".join(
            f"<tr><td>{i}</td><td>{z['global_order_before'].get(i)}</td>"
            f"<td>{z['global_order'].get(i)}</td><td>{z['group_order'].get(i)}</td></tr>"
            for i in sorted(set(z["global_order"]),
                            key=lambda k: z["global_order"][k]))
        bad = ""
        if z["unreachable"]:
            items = ", ".join(f"element {i} asked for global {d['asked']} but group order can only "
                              f"reach {d['got']}" for i, d in z["unreachable"].items())
            bad = (f"<p class='bad'>group-local order cannot express this move: {esc(items)}. "
                   f"The predictor will be re-prompted with the closest it can represent; the "
                   f"global picture above is what the judge actually asked for.</p>")
        zo = (f"<h2>z-order <span class='muted'>moved {z['moved']}, "
              f"group matches global: {z['group_matches_global']}</span></h2>{bad}"
              f"<table><tr><th>element</th><th>global before</th><th>global after</th>"
              f"<th>group after</th></tr>{rows}</table>")

    plan_patch = (f"<h2>plan patch</h2><pre>{esc(json.dumps(row['plan_patch'], ensure_ascii=False, indent=2))}</pre>"
                  if row["plan_patch"] else "")

    retry = ""
    if row.get("retry"):
        rt = row["retry"]
        shots = "".join(
            f"<div class='cand'><div>retry {k}</div>"
            f"<img src='/img?p={urllib.parse.quote(png)}'>"
            f"<pre>{esc(txt[:280])}</pre></div>"
            for k, (png, txt) in enumerate(zip(rt["renders"], rt["texts"])) if png)
        warn = (f"<p class='bad'>{esc(rt['checkpoint_mismatch'])}</p>"
                if rt.get("checkpoint_mismatch") else
                f"<p class='muted'>{esc(rt['checkpoint_note'])}</p>"
                if rt.get("checkpoint_note") else "")
        retry = (warn + f"<h2>predictor re-run <span class='muted'>{len(rt['renders'])} samples, "
                 f"temperature {rt['temperature']}</span></h2>"
                 f"<p class='muted'>instruction before</p><pre>{esc(rt['layout_instruction_before'])}</pre>"
                 f"<p class='muted'>instruction after</p><pre>{esc(rt['layout_instruction_after'])}</pre>"
                 f"<div class='grid'>{shots}</div>")
    elif row.get("action") == "retry_with_feedback":
        retry = (f"<h2>retry_with_feedback</h2><p class='muted'>{esc(row.get('retry_reason'))}</p>"
                 f"<pre>{esc(row.get('layout_instruction') or '(no layout_instruction returned)')}</pre>"
                 f"<p class='muted'>tick the retry box to re-run the predictor on it</p>")
    err = f"<p class='bad'>request failed: {esc(row.get('error'))}</p>" if row.get("error") else ""

    return f"""
{err}
<h2>{esc(case.label)} — run chose {case.original_choice}, judge chose
  <b class='{"ok" if row["agrees_with_run"] else "bad"}'>{row['choice']}</b>
  <span class='muted'>[{esc(row['mode'])}] {esc(row.get('model'))} {row.get('seconds', 0)}s
  {esc(row.get('tokens') or '')} tok</span></h2>
<p>{esc(row['reason'])}</p>
<div class='grid'>{cands}</div>
{edits}{compare}{zo}{plan_patch}{retry}
<h2>plan</h2><pre>{esc(json.dumps(case.plan, ensure_ascii=False, indent=2))}</pre>
<h2>raw reply</h2><pre>{esc(decision['raw'][:4000])}</pre>
<details><summary class='muted'>prompt sent ({len(prompt_text)} chars)</summary>
<pre>{esc(prompt_text)}</pre></details>"""


def make_handler(state: State):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, ctype, body):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            q = urllib.parse.parse_qs(u.query)
            if u.path == "/":
                return self._send(200, "text/html; charset=utf-8", page(state, None))
            if u.path == "/prompt":
                name = os.path.basename(q.get("name", [""])[0])
                p = os.path.join(PROMPT_DIR, name)
                body = open(p, encoding="utf-8").read() if os.path.exists(p) else ""
                return self._send(200, "text/plain; charset=utf-8", body.encode())
            if u.path == "/img":
                p = q.get("p", [""])[0]
                if not os.path.exists(p):
                    return self._send(404, "text/plain", b"no image")
                with open(p, "rb") as fh:
                    return self._send(200, "image/png", fh.read())
            return self._send(404, "text/plain", b"not found")

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            f = urllib.parse.parse_qs(self.rfile.read(n).decode("utf-8"))

            def one(k, d=""):
                return (f.get(k) or [d])[0]

            try:
                case = cases_mod.load_case(state.run, one("dirname"), one("turn"))
                if case is None:
                    return self._send(200, "text/html", b"<p class='bad'>case not found</p>")

                template = one("prompt")
                if one("save"):
                    name = os.path.basename(one("prompt_name")) or "scratch.txt"
                    with open(os.path.join(PROMPT_DIR, name), "w", encoding="utf-8") as fh:
                        fh.write(template)

                model = one("model").strip()
                spec = one("backend", "vllm")
                if spec == "vllm":
                    probe = backends.VLLMBackend("", url=one("vllm_url"))
                    served = probe.served_models()
                    if not served:
                        return self._send(200, "text/html",
                                          b"<p class='bad'>no vLLM server at that URL</p>")
                    model = model or served[0]
                else:
                    model = model or "gpt-5"

                backend = backends.make_backend(
                    spec, model=model, vllm_url=one("vllm_url"),
                    openai_key=state.openai_key,
                    temperature=float(one("temperature", "0") or 0),
                    max_tokens=int(one("max_tokens", "1024") or 1024))

                runner = state.retry_runner() if one("retry") else None
                with LOCK:
                    row = judge_debug.run_case(
                        case, template, backend, state.out,
                        order_mode=actions.run_order_mode(state.run),
                        retry_runner=runner,
                        retry_n=int(one("retry_n", "5") or 5),
                        retry_temperature=float(one("retry_temperature", "1.0") or 1.0))
                decision = actions.parse_response(
                    open(os.path.join(state.out, case.dirname, case.turn, "raw.txt"),
                         encoding="utf-8").read(), len(case.candidates))
                prompt_text = open(os.path.join(state.out, case.dirname, case.turn, "prompt.txt"),
                                   encoding="utf-8").read()
                html_out = result_html(case, row, decision, prompt_text,
                                       row.get("edited_png"), row["chosen_png"])
                return self._send(200, "text/html; charset=utf-8", html_out.encode("utf-8"))
            except RuntimeError as exc:
                # configuration problems (missing key, unknown backend) -- say what to do, not
                # where it raised
                return self._send(200, "text/html; charset=utf-8",
                                  f"<p class='bad'>{esc(exc)}</p>".encode())
            except Exception:
                tb = traceback.format_exc()
                return self._send(200, "text/html; charset=utf-8",
                                  f"<pre class='bad'>{esc(tb)}</pre>".encode())

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=judge_debug.DEFAULT_RUN)
    ap.add_argument("--out", default=os.path.join(HERE, "OUT", "lab"))
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8620)
    ap.add_argument("--openai-key", default=None,
                    help="for the openai backend; defaults to $OPENAI_API_KEY")
    ap.add_argument("--retry-gpu", type=int, default=None,
                    help="GPU for re-running the predictor on retry_with_feedback; "
                         "omitted = the retry box stays disabled")
    ap.add_argument("--retry-model", default=None,
                    help="predictor checkpoint for the retry (default: the pipeline's)")
    ap.add_argument("--limit", type=int, default=0,
                    help="cases to list; 0 (default) means every one in the run")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    state = State(a.run, a.out, openai_key=a.openai_key, limit=a.limit,
                  retry_gpu=a.retry_gpu, retry_model=a.retry_model)
    have_key = bool(a.openai_key or os.environ.get("OPENAI_API_KEY"))
    key_note = ("key present" if have_key
                else "NO KEY -- export OPENAI_API_KEY or pass --openai-key to use it")
    print(f"[judge-lab] {len(state.case_list)} cases from {state.n_designs} designs "
          f"in {a.run}")
    print(f"[judge-lab] openai backend: {key_note}")
    print(f"[judge-lab] http://{a.host}:{a.port}/   (results -> {a.out})")
    ThreadingHTTPServer((a.host, a.port), make_handler(state)).serve_forever()


if __name__ == "__main__":
    main()

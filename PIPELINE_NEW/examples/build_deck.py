"""Emit the pipeline walkthrough deck with every asset inlined."""
import html
import json
import os

A = json.load(open("/home/cvlab19/project/jaeho/.claude_cfg/jobs/48bd811f/tmp/assets.json"))
M = A["meta"]
OUT = "/home/cvlab19/project/jaeho/elem2design/PIPELINE_NEW/examples/pipeline_deck.html"

PLANNER_TOK = [(0, 7905, 1561, 26), (1, 11903, 2466, 27), (2, 15913, 3371, 28), (3, 18732, 4034, 29)]
PRED_TOK = [(0, 2778, 661, 27), (1, 3773, 882, 29), (2, 5785, 1446, 49), (3, 8757, 2216, 50)]
ROLE_EN = {"background block": "Background", "decorative block": "Decoration",
           "visual/hero block": "Hero visuals", "title/headline block": "Headline"}
WHY_EN = {"why_this_group": "why this group", "why_now": "why now",
          "why_this_layout": "why this layout"}


def esc(s):
    return html.escape(s or "")


def pane(text, cls=""):
    return f'<pre class="pane {cls}">{esc(text)}</pre>'


CSS = """
*{box-sizing:border-box}
:root{
  --ground:#F1F2F5; --surface:#FFFFFF; --sunken:#E8EAEE;
  --ink:#14161B; --muted:#69707E; --rule:#DADDE3;
  --planner:#00707F; --predictor:#BE2E63; --judge:#8C6B08;
  --planner-wash:#E3F2F4; --predictor-wash:#FAE7EE; --judge-wash:#F6EEDB;
  --shadow:0 1px 2px rgba(20,22,27,.06),0 8px 24px -12px rgba(20,22,27,.18);
}
@media (prefers-color-scheme: dark){
  :root:not([data-theme="light"]){
    --ground:#131519; --surface:#1B1E24; --sunken:#22262D;
    --ink:#E9EBF0; --muted:#98A0AF; --rule:#2B313A;
    --planner:#4FBECC; --predictor:#F2749F; --judge:#D9AC44;
    --planner-wash:#122A2E; --predictor-wash:#2E1620; --judge-wash:#2B2410;
    --shadow:0 1px 2px rgba(0,0,0,.4),0 10px 28px -14px rgba(0,0,0,.7);
  }
}
:root[data-theme="dark"]{
  --ground:#131519; --surface:#1B1E24; --sunken:#22262D;
  --ink:#E9EBF0; --muted:#98A0AF; --rule:#2B313A;
  --planner:#4FBECC; --predictor:#F2749F; --judge:#D9AC44;
  --planner-wash:#122A2E; --predictor-wash:#2E1620; --judge-wash:#2B2410;
  --shadow:0 1px 2px rgba(0,0,0,.4),0 10px 28px -14px rgba(0,0,0,.7);
}
html{scroll-behavior:smooth}
body{margin:0; background:var(--ground); color:var(--ink);
  font:16px/1.6 system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",sans-serif;
  scroll-snap-type:y proximity}
.mono{font-family:ui-monospace,SFMono-Regular,"SF Mono",Menlo,Consolas,monospace}

section{scroll-snap-align:start; min-height:100vh; padding:46px 36px 54px 88px;
  display:flex; flex-direction:column; gap:16px; position:relative;
  border-bottom:1px solid var(--rule); background:var(--ground)}
.rail{position:absolute; left:0; top:0; bottom:0; width:56px; border-right:1px solid var(--rule);
  display:flex; flex-direction:column; align-items:center; padding-top:46px; gap:10px;
  background:var(--surface)}
.rail .num{font:600 11px/1.2 ui-monospace,monospace; letter-spacing:.06em; color:var(--muted);
  text-align:center}
.rail .band{width:4px; flex:1; border-radius:2px; background:var(--rule)}
.rail.t0 .band{background:linear-gradient(var(--planner),var(--predictor),var(--judge))}

h1{font-size:clamp(30px,4.2vw,52px); line-height:1.04; margin:0; letter-spacing:-.025em;
  font-weight:700; text-wrap:balance; max-width:20ch}
h2{font-size:clamp(20px,2.3vw,28px); margin:0; letter-spacing:-.02em; font-weight:700;
  text-wrap:balance}
h3{font-size:12px; margin:0; letter-spacing:.1em; text-transform:uppercase; font-weight:700;
  font-family:ui-monospace,monospace}
p{margin:0; max-width:66ch}
.lede{font-size:clamp(15px,1.4vw,18px); color:var(--muted); max-width:62ch}
.eyebrow{font:600 11px/1 ui-monospace,monospace; letter-spacing:.14em; text-transform:uppercase;
  color:var(--muted)}

.cols{display:grid; gap:16px; align-items:start}
.c3{grid-template-columns:repeat(3,minmax(0,1fr))}
.c2{grid-template-columns:minmax(0,1fr) minmax(0,1fr)}
@media (max-width:1000px){.c3,.c2{grid-template-columns:1fr}}

.card{background:var(--surface); border:1px solid var(--rule); border-radius:10px; padding:14px;
  box-shadow:var(--shadow); min-width:0}
.card>header{display:flex; align-items:center; gap:8px; margin-bottom:9px}
.dot{width:9px; height:9px; border-radius:50%; flex:none}
.planner .dot{background:var(--planner)} .predictor .dot{background:var(--predictor)}
.judge .dot{background:var(--judge)}
.planner h3{color:var(--planner)} .predictor h3{color:var(--predictor)} .judge h3{color:var(--judge)}
.planner{border-top:3px solid var(--planner)}
.predictor{border-top:3px solid var(--predictor)}
.judge{border-top:3px solid var(--judge)}

.pane{margin:0; background:var(--sunken); border:1px solid var(--rule); border-radius:7px;
  padding:10px 12px; font:11.5px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace;
  white-space:pre-wrap; word-break:break-word; max-height:210px; overflow:auto; color:var(--ink)}
.pane.sm{max-height:150px}
.pane.full{font-size:9.5px; line-height:1.42; padding:9px 11px; max-height:none}
.pane.two{column-count:2; column-gap:16px; column-rule:1px solid var(--rule)}
.pane.three{column-count:3; column-gap:16px; column-rule:1px solid var(--rule)}
.c64{grid-template-columns:minmax(0,1.35fr) minmax(0,1fr)}
@media (max-width:1000px){.c64{grid-template-columns:1fr}}
.plabel{display:flex; justify-content:space-between; align-items:baseline; gap:8px;
  font:600 10.5px/1 ui-monospace,monospace; letter-spacing:.07em; color:var(--muted);
  text-transform:uppercase; margin-bottom:7px}
.plabel em{font-style:normal; text-transform:none; letter-spacing:0}

img{display:block; max-width:100%; border-radius:5px}
.shot{background:var(--sunken); border:1px solid var(--rule); border-radius:8px; padding:5px}
.thumbs{display:flex; flex-wrap:wrap; gap:8px}
.thumb{width:92px}
.thumb img{width:100%; background:#FFFFFF; border:1px solid var(--rule); aspect-ratio:1;
  object-fit:contain}
.thumb .cap{font:10.5px/1.3 ui-monospace,monospace; color:var(--muted); margin-top:3px}
.thumb.txt{width:auto; max-width:220px}
.inv{display:flex; flex-wrap:wrap; gap:9px}
.inv .thumb{width:104px}
.inv .thumb.txt{width:auto; max-width:200px}
.inv .thumb.txt .box{min-height:74px}
.thumb.txt .box{background:var(--sunken); border:1px dashed var(--rule); border-radius:5px;
  padding:9px 11px; font:13px/1.35 system-ui,sans-serif; color:var(--ink); min-height:52px;
  display:flex; align-items:center}

.strip{background:var(--surface); border:1px solid var(--rule); border-left:3px solid var(--ink);
  border-radius:10px; padding:12px 14px; box-shadow:var(--shadow)}
.strip .lbl{font:600 11px/1 ui-monospace,monospace; letter-spacing:.1em; text-transform:uppercase;
  color:var(--muted); margin-bottom:9px}

.cands{display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:9px}
.cand{border:2px solid var(--rule); border-radius:8px; padding:5px; background:var(--surface)}
.cand.pick{border-color:var(--judge); background:var(--judge-wash)}
.cand .cap{font:10.5px/1.3 ui-monospace,monospace; color:var(--muted); margin-top:5px;
  display:flex; justify-content:space-between; gap:5px}
.cand.pick .cap{color:var(--judge); font-weight:700}

.why{display:flex; flex-direction:column; gap:7px; margin-top:9px}
.why div{border-left:2px solid var(--planner); padding-left:9px}
.why b{display:block; font:600 10.5px/1.4 ui-monospace,monospace; letter-spacing:.07em;
  color:var(--planner); text-transform:uppercase}
.why span{font-size:12.5px; line-height:1.45; color:var(--ink)}

table{border-collapse:collapse; font-size:13px; font-variant-numeric:tabular-nums; width:100%}
th,td{border-bottom:1px solid var(--rule); padding:6px 10px; text-align:right}
th:first-child,td:first-child{text-align:left}
th{font:600 10.5px/1 ui-monospace,monospace; letter-spacing:.08em; text-transform:uppercase;
  color:var(--muted)}
td.mono{font-family:ui-monospace,monospace}

.tag{display:inline-block; font:600 11px/1 ui-monospace,monospace; letter-spacing:.06em;
  padding:5px 9px; border-radius:20px; border:1px solid var(--rule); color:var(--muted)}
.tag.p{color:var(--planner); border-color:var(--planner); background:var(--planner-wash)}
.tag.d{color:var(--predictor); border-color:var(--predictor); background:var(--predictor-wash)}
.tag.j{color:var(--judge); border-color:var(--judge); background:var(--judge-wash)}
.row{display:flex; gap:9px; flex-wrap:wrap; align-items:center}

.flow{display:flex; align-items:stretch; flex-wrap:wrap}
.step{flex:1 1 145px; background:var(--surface); border:1px solid var(--rule); border-radius:9px;
  padding:12px; min-width:0}
.arrow{display:flex; align-items:center; color:var(--muted); padding:0 8px; font-size:18px}
.step .n{font:600 10.5px/1 ui-monospace,monospace; color:var(--muted); letter-spacing:.1em}
.step .t{font-weight:700; margin:4px 0 3px}
.step .s{font-size:12.5px; color:var(--muted)}

.note{border-left:3px solid var(--rule); padding-left:13px; color:var(--muted); font-size:13.5px;
  max-width:64ch}
footer{padding:32px 36px 52px 88px; color:var(--muted); font-size:13px;
  border-top:1px solid var(--rule); background:var(--ground)}
a{color:var(--planner)}
:focus-visible{outline:2px solid var(--planner); outline-offset:2px}
@media (prefers-reduced-motion:reduce){html{scroll-behavior:auto}}

/* one plate per page when printed to PDF; the page is sized to the tallest plate (1187px)
   and panes expand, because a PDF reader cannot scroll a clipped code block */
@media print{
  @page{size:1500px 1215px; margin:0}
  html,body{background:#FFFFFF}
  body{scroll-snap-type:none}
  section{min-height:0; height:auto; break-after:page; page-break-after:always;
    break-inside:avoid; border-bottom:none; overflow:visible}
  .pane{max-height:none; overflow:visible}
  .card{box-shadow:none; break-inside:avoid}
  footer{break-before:page}
}
"""


def rail(n, cls=""):
    return f'<div class="rail {cls}"><div class="num">{n}</div><div class="band"></div></div>'


def group_thumbs(group):
    out = []
    for g in group:
        if "src" in g:
            out.append(f'<div class="thumb"><img src="{g["src"]}" alt="element {g["id"]}">'
                       f'<div class="cap">el {g["id"]}</div></div>')
        else:
            out.append(f'<div class="thumb txt"><div class="box">{esc(g["text"])}</div>'
                       f'<div class="cap">el {g["id"]} · text</div></div>')
    return "".join(out)


S = []

S.append(f"""
<section>{rail("00", "t0")}
  <div class="eyebrow">PIPELINE_NEW · planner ▸ predictor ▸ judge</div>
  <h1>Four Turns to a Poster</h1>
  <p class="lede">A design is not laid out in one shot. The planner commits to a single group,
    the predictor places it three times, the judge keeps one. The kept canvas becomes the next
    turn's input, so all three models work from what the others just did.</p>
  <div class="row">
    <span class="tag p">planner · Qwen3-VL-8B + LoRA</span>
    <span class="tag d">predictor · LLaVA-Llama-3.1-8B</span>
    <span class="tag j">judge · Qwen3.5-9B</span>
  </div>
  <div class="cols c2" style="margin-top:4px">
    <div class="card"><header><h3>Input — assets and intent</h3></header>
      <p style="font-size:13.5px;color:var(--muted);margin-bottom:9px">
        {esc(M['title'])}<br>{esc(M['intention'])}</p>
      <div class="thumbs">{''.join(
        f'<div class="thumb"><img src="{e["src"]}" alt="element {e["id"]}"><div class="cap">el {e["id"]}</div></div>'
        for e in A['elements'][:6])}</div>
      <p style="font-size:12.5px;color:var(--muted);margin-top:9px">
        {M['n_elements']} elements ({len(M['image_element_ids'])} image · 3 text) ·
        canvas {M['canvas'][0]}×{M['canvas'][1]}</p>
    </div>
    <div class="card"><header><h3>Output — four turns later</h3></header>
      <div class="shot"><img src="{A['final']}" alt="final render"></div>
    </div>
  </div>
</section>""")

S.append(f"""
<section>{rail("assets")}
  <div class="eyebrow">Input inventory</div>
  <h2>All {M['n_elements']} elements, exactly as the pipeline receives them</h2>
  <p class="lede">The planner sees every one of these on turn 0 and decides which belong together.
    Image assets arrive as transparent PNGs, shown here composited on white the way the model gets
    them; text elements arrive as strings, with no image at all.</p>
  <div class="strip"><div class="lbl">
    {len(M['image_element_ids'])} image assets &nbsp;·&nbsp; 3 text strings &nbsp;·&nbsp;
    canvas {M['canvas'][0]}×{M['canvas'][1]}</div>
    <div class="inv">{''.join(
      (f'<div class="thumb"><img src="{e["src"]}" alt="element {e["id"]}">'
       f'<div class="cap">el {e["id"]}</div></div>') if "src" in e else
      (f'<div class="thumb txt"><div class="box">{esc(e["text"])}</div>'
       f'<div class="cap">el {e["id"]} · text</div></div>')
      for e in A['all_elements'])}</div></div>
  <p class="note">Element ids are the pipeline's own numbering and carry no ordering — element 0 is
    the background here, but in most designs it is not. Working out what each asset actually is,
    from the picture alone, is the planner's job.</p>
  <p class="note">A few tiles look almost blank — el 4 and el 14 among them. They are not broken
    thumbnails: those assets are white ink on transparency, and flattening them onto white is what
    erases them. The model is handed the same blank square. Across the training set this happens to
    <b>9.9%</b> of element assets.</p>
</section>""")

S.append(f"""
<section>{rail("01")}
  <div class="eyebrow">Inside one turn</div>
  <h2>Plan it, draw it three times, keep one</h2>
  <p class="lede">Every turn runs these five steps. The canvas chosen at the end goes back in
    as input to both the planner and the predictor.</p>
  <div class="flow">
    <div class="step"><div class="n">01</div><div class="t" style="color:var(--planner)">planner</div>
      <div class="s">Picks <b>one group</b> from what is left, with a role, a rationale and a placement instruction</div></div>
    <div class="arrow">▸</div>
    <div class="step"><div class="n">02</div><div class="t" style="color:var(--predictor)">predictor ×3</div>
      <div class="s">Samples that group's boxes, fonts and colours three times</div></div>
    <div class="arrow">▸</div>
    <div class="step"><div class="n">03</div><div class="t">render ×3</div>
      <div class="s">Renders each cumulative prediction with skia</div></div>
    <div class="arrow">▸</div>
    <div class="step"><div class="n">04</div><div class="t" style="color:var(--judge)">judge</div>
      <div class="s">Of the candidates that placed every element, the one that fits the plan</div></div>
    <div class="arrow">▸</div>
    <div class="step"><div class="n">05</div><div class="t">canvas</div>
      <div class="s">Input to the next turn</div></div>
  </div>
  <div class="card" style="margin-top:4px"><header><h3>Five retrieved reference designs</h3></header>
    <div class="thumbs">{''.join(
      f'<div class="thumb"><img src="{r}" alt="reference {i+1}"><div class="cap">ref {i+1}</div></div>'
      for i, r in enumerate(A['refs']))}</div>
    <p class="note" style="margin-top:11px">The references are the top-5 nearest designs, retrieved
      before the run. The planner borrows their composition, never their elements — they are the
      last 5 of the {A['turns'][0]['n_planner_img']} images it receives on turn 0.</p>
  </div>
</section>""")

def _cols(text):
    """Wide prompts read better split; narrow ones do not need it."""
    n = len(text.splitlines())
    return "three" if n > 55 else ("two" if n > 22 else "")


def prompts_plate(num, who, cls, title, lede, blocks, tail=""):
    body = "".join(f"""
  <div class="card {cls}"><header><span class="dot"></span><h3>{label}</h3></header>
    <div class="plabel"><span>{len(text)} chars · {len(text.splitlines())} lines</span>
      <em>{note}</em></div>
    {pane(text, "full " + _cols(text))}
  </div>""" for label, text, note in blocks)
    return f"""
<section>{rail(num)}
  <div class="eyebrow">{who} input</div>
  <h2>{title}</h2>
  <p class="lede">{lede}</p>
  {body}
  {tail}
</section>"""


T = A["turns"]

S.append(prompts_plate(
    "planner", "planner", "planner",
    "What the planner is asked — first turn",
    "The opening turn carries the whole brief: title, intention, canvas, every element as a JSON "
    "line with its own image slot, five references, and the output contract. It is sent once.",
    [("turn 0 — the full brief", T[0]["planner_prompt"], "26 &lt;image&gt; slots")]))

S.append(prompts_plate(
    "planner", "planner", "planner",
    "What the planner is asked — continuations",
    "After the first turn the brief is never repeated: it is still in the conversation. Each "
    "continuation sends the current canvas and the elements still unassigned, and nothing else.",
    [(f"turn {i} — continuation", T[i]["planner_prompt"],
      "1 &lt;image&gt; — the canvas") for i in (1, 2)]))

S.append(prompts_plate(
    "planner", "planner", "planner",
    "The last continuation, and what is left of the brief",
    "By turn 3 only the three text elements remain, so the inventory the planner is handed is three "
    "lines long. Everything else it needs is behind it in the conversation.",
    [("turn 3 — continuation", T[3]["planner_prompt"], "1 &lt;image&gt; — the canvas")]))

for lo, hi, sub in ((0, 1, "first turn and the first continuation"),
                    (2, 3, "the remaining continuations")):
    S.append(prompts_plate(
        "predictor", "predictor", "predictor",
        f"What the predictor is asked — {sub}",
        "The predictor is handed the planner's group verbatim — role, rationale, instruction — and "
        "asked for that group only. Turn 0 also carries the full element inventory and the five "
        "references; later turns carry the canvas and this group's own assets."
        if lo == 0 else
        "Every continuation opens with the canvas as it stands, then the group to place. The group "
        "block is the planner's JSON copied through untouched.",
        [(f"turn {i} — {'first turn' if i == 0 else 'continuation'}", T[i]["predictor_prompt"],
          f"{T[i]['n_pred_img']} image(s) this turn") for i in (lo, hi)]))

for i in (2, 3):
    S.append(prompts_plate(
        "judge", "judge", "judge",
        f"What the judge is asked — turn {i}",
        "The judge sees the plan, the canvas as it stood before the turn, and the candidates — "
        "never the coordinates. It ranks on five criteria in order, and is told explicitly not to "
        "penalise a candidate for elements that have not been placed yet."
        if i == 2 else
        "The same referee prompt, rebuilt for the headline group. Only the plan, the element list "
        "and the images change; the criteria and the output contract are fixed.",
        [(f"turn {i} — group {T[i]['plan']['group_id']}", T[i]["judge_prompt"],
          f"{T[i]['distinct']} distinct candidates")],
        tail=('<p class="note">Turns 0 and 1 have no judge prompt at all: their three candidates '
              'came out byte-identical, so the pipeline skipped the call rather than pay for a '
              'verdict that could not matter.</p>') if i == 3 else ""))

for i, t in enumerate(A["turns"]):
    plan = t["plan"]
    chosen = t["judge"].get("chosen", 0)
    mode = t["judge"].get("mode", "")
    identical = mode == "identical_candidates"
    els = plan["elements"]
    els_s = (", ".join(str(x) for x in els) if len(els) <= 8
             else f"{els[0]}, {els[1]}, … , {els[-1]}  ({len(els)} total)")
    rat = plan.get("rationale") or {}
    why = "".join(f'<div><b>{WHY_EN.get(k, k)}</b><span>{esc(v)}</span></div>'
                  for k, v in rat.items() if v)
    cands = "".join(
        f'<div class="cand{" pick" if k == chosen and not identical else ""}">'
        f'<img src="{c}" alt="candidate {k}">'
        f'<div class="cap"><span>cand {k}</span><span>{"kept" if k == chosen else ""}</span></div></div>'
        for k, c in enumerate(t["cands"]))
    if identical:
        jbody = ('<p style="font-size:13px;color:var(--muted)">All three candidates came out identical, so '
                 'the judge was never called — with a single element, three samples agree.</p>')
    else:
        jbody = (pane(t["judge_raw"], "sm") +
                 f'<p style="font-size:12.5px;color:var(--muted);margin-top:7px">'
                 f'The judge counts candidates from 1 — its <span class="mono">choice {chosen+1}</span> is '
                 f'<span class="mono">cand {chosen}</span> in the code. {t["distinct"]} distinct candidates.</p>')
    S.append(f"""
<section>{rail(f"turn {i}")}
  <div class="eyebrow">turn {i} · group {plan['group_id']} · {esc(plan['role'])}</div>
  <h2>{esc(ROLE_EN.get(plan['role'], plan['role']))} — element {esc(els_s)}</h2>
  <div class="strip"><div class="lbl">{len(t['group'])} elements this turn places</div>
    <div class="thumbs">{group_thumbs(t['group'])}</div></div>
  <div class="cols c3">
    <div class="card planner"><header><span class="dot"></span><h3>planner</h3></header>
      <p style="font-size:13px;margin-bottom:4px">{esc(plan['layout_instruction'][:300])}</p>
      <div class="why">{why}</div>
    </div>
    <div class="card predictor"><header><span class="dot"></span><h3>predictor · 3 candidates</h3></header>
      <div class="cands">{cands}</div>
      {pane(t['accepted'][:340], "sm")}
    </div>
    <div class="card judge"><header><span class="dot"></span><h3>judge → next canvas</h3></header>
      {jbody}
      <div class="shot" style="margin-top:9px"><img src="{t['canvas']}" alt="canvas after turn {i}"></div>
    </div>
  </div>
</section>""")

rows = "".join(
    f"<tr><td class='mono'>turn {p[0]}</td><td class='mono'>{p[0]+1}</td>"
    f"<td class='mono'>{p[2]:,}</td><td class='mono'>{p[3]}</td>"
    f"<td class='mono'>{d[2]:,}</td><td class='mono'>{d[3]}</td></tr>"
    for p, d in zip(PLANNER_TOK, PRED_TOK))
S.append(f"""
<section>{rail("02")}
  <div class="eyebrow">The conversation accumulates</div>
  <h2>Answering turn 3 means reading all three earlier turns again</h2>
  <p class="lede">Both models carry the whole prior conversation as a prefix. The images stack
    with it, so the k-th <span class="mono">&lt;image&gt;</span> slot binds to the k-th image across
    the entire conversation.</p>
  <div class="cols c2">
    <div class="card">
      <table>
        <tr><th>turn</th><th>conv. turns</th><th style="color:var(--planner)">planner tokens</th>
            <th style="color:var(--planner)">images</th>
            <th style="color:var(--predictor)">predictor tokens</th>
            <th style="color:var(--predictor)">images</th></tr>
        {rows}
      </table>
      <p class="note" style="margin-top:12px">The predictor's image count jumps 29 → 49 at turn 2
        because that turn places 19 image elements at once.</p>
    </div>
    <div class="card"><header><h3>The string the predictor actually receives at turn 3 (tail)</h3></header>
      {pane(A['turns'][3]['predictor_prompt'][-850:])}
      <p class="note" style="margin-top:10px">
        The saved <span class="mono">predictor_prompt.txt</span> holds only that turn's new message.
        What the model gets is 8,757 characters with every earlier turn attached.</p>
    </div>
  </div>
  <p class="note">Only the kept candidate enters the history — the two discarded ones and the
    judge's verdict leave no trace, so the predictor remembers only what it committed to.</p>
</section>""")

S.append(f"""
<section>{rail("03")}
  <div class="eyebrow">Result</div>
  <h2>The canvas after four turns, next to the target</h2>
  <div class="cols c2">
    <div class="card"><header><h3>Pipeline output</h3></header>
      <div class="shot"><img src="{A['final']}" alt="pipeline output"></div></div>
    <div class="card"><header><h3>Ground truth — the curated render</h3></header>
      <div class="shot"><img src="{A['gt']}" alt="ground truth"></div></div>
  </div>
  <p class="note">All 24 elements were placed, and the grouping and order follow the same
    structure as the ground truth. What differs is the size and position of the text block — the
    thing this pipeline gets wrong most often.</p>
</section>""")

body = "\n".join(S) + f"""
<footer>
  design <span class="mono">{esc(M['design_id'])}</span> · test split ·
  run <span class="mono">PIPELINE_TEST/run2</span><br>
  Every image, prompt and judge verdict here is a real run artifact, reproduced untouched.
</footer>"""

open(OUT, "w").write(f'<title>Four Turns to a Poster</title>\n<style>{CSS}</style>\n{body}\n')
print(f"{OUT}  ({os.path.getsize(OUT)/1e6:.2f} MB)")

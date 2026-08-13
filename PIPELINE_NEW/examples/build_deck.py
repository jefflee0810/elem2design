"""Emit the pipeline walkthrough deck with every asset inlined."""
import html
import json
import os

A = json.load(open("/home/cvlab19/project/jaeho/.claude_cfg/jobs/48bd811f/tmp/assets.json"))
M = A["meta"]
OUT = "/home/cvlab19/project/jaeho/elem2design/PIPELINE_NEW/examples/pipeline_deck.html"

PLANNER_TOK = [(0, 7905, 1561, 26), (1, 11903, 2466, 27), (2, 15913, 3371, 28), (3, 18732, 4034, 29)]
PRED_TOK = [(0, 2778, 661, 27), (1, 3773, 882, 29), (2, 5785, 1446, 49), (3, 8757, 2216, 50)]
ROLE_KO = {"background block": "배경", "decorative block": "장식",
           "visual/hero block": "주요 비주얼", "title/headline block": "제목"}
WHY_KO = {"why_this_group": "왜 이 묶음인가", "why_now": "왜 지금인가",
          "why_this_layout": "왜 이 배치인가"}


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

img{display:block; max-width:100%; border-radius:5px}
.shot{background:var(--sunken); border:1px solid var(--rule); border-radius:8px; padding:5px}
.thumbs{display:flex; flex-wrap:wrap; gap:8px}
.thumb{width:92px}
.thumb img{width:100%; background:#FFFFFF; border:1px solid var(--rule); aspect-ratio:1;
  object-fit:contain}
.thumb .cap{font:10.5px/1.3 ui-monospace,monospace; color:var(--muted); margin-top:3px}
.thumb.txt{width:auto; max-width:220px}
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

/* one plate per page when printed to PDF; the page is sized to the tallest plate (1135px)
   and panes expand, because a PDF reader cannot scroll a clipped code block */
@media print{
  @page{size:1500px 1160px; margin:0}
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
  <p class="lede">디자인 하나를 한 번에 만들지 않는다. planner 가 다음 그룹 하나만 계획하고,
    predictor 가 그것을 세 번 예측하고, judge 가 하나를 고른다. 선택된 캔버스가 다음 turn 의
    입력이 되어 세 모델이 서로의 결과를 보며 진행한다.</p>
  <div class="row">
    <span class="tag p">planner · Qwen3-VL-8B + LoRA</span>
    <span class="tag d">predictor · LLaVA-Llama-3.1-8B</span>
    <span class="tag j">judge · Qwen3.5-9B</span>
  </div>
  <div class="cols c2" style="margin-top:4px">
    <div class="card"><header><h3>입력 — 요소와 의도</h3></header>
      <p style="font-size:13.5px;color:var(--muted);margin-bottom:9px">
        {esc(M['title'])}<br>{esc(M['intention'])}</p>
      <div class="thumbs">{''.join(
        f'<div class="thumb"><img src="{e["src"]}" alt="element {e["id"]}"><div class="cap">el {e["id"]}</div></div>'
        for e in A['elements'][:6])}</div>
      <p style="font-size:12.5px;color:var(--muted);margin-top:9px">
        요소 {M['n_elements']}개 (이미지 {len(M['image_element_ids'])} · 텍스트 3) ·
        캔버스 {M['canvas'][0]}×{M['canvas'][1]}</p>
    </div>
    <div class="card"><header><h3>출력 — 4 turn 뒤</h3></header>
      <div class="shot"><img src="{A['final']}" alt="final render"></div>
    </div>
  </div>
</section>""")

S.append(f"""
<section>{rail("01")}
  <div class="eyebrow">한 turn 안에서</div>
  <h2>계획하고, 세 번 그리고, 고른다</h2>
  <p class="lede">turn 마다 이 다섯 단계가 반복된다. 마지막에 선택된 캔버스가 다음 turn 의
    planner 와 predictor 양쪽 입력으로 되돌아간다.</p>
  <div class="flow">
    <div class="step"><div class="n">01</div><div class="t" style="color:var(--planner)">planner</div>
      <div class="s">남은 요소 중 <b>그룹 하나</b>를 골라 역할·근거·배치 지시를 낸다</div></div>
    <div class="arrow">▸</div>
    <div class="step"><div class="n">02</div><div class="t" style="color:var(--predictor)">predictor ×3</div>
      <div class="s">그 그룹의 좌표·폰트·색을 세 번 샘플링</div></div>
    <div class="arrow">▸</div>
    <div class="step"><div class="n">03</div><div class="t">render ×3</div>
      <div class="s">누적 예측을 skia 로 렌더</div></div>
    <div class="arrow">▸</div>
    <div class="step"><div class="n">04</div><div class="t" style="color:var(--judge)">judge</div>
      <div class="s">요소를 다 배치한 후보들 중 계획에 맞는 하나</div></div>
    <div class="arrow">▸</div>
    <div class="step"><div class="n">05</div><div class="t">canvas</div>
      <div class="s">다음 turn 의 입력</div></div>
  </div>
  <div class="cols c2" style="margin-top:4px">
    <div class="card"><header><h3>planner 가 turn 0 에 받는 것</h3></header>
      {pane(A['turns'][0]['planner_prompt'][:1400])}
      <p style="font-size:12.5px;color:var(--muted);margin-top:7px">
        이미지 {A['turns'][0]['n_planner_img']}장 — 요소 자산 전체 + 검색된 참조 5장</p>
    </div>
    <div class="card"><header><h3>검색된 참조 디자인 5장</h3></header>
      <div class="thumbs">{''.join(
        f'<div class="thumb"><img src="{r}" alt="reference {i+1}"><div class="cap">ref {i+1}</div></div>'
        for i, r in enumerate(A['refs']))}</div>
      <p class="note" style="margin-top:11px">참조는 유사 디자인 Top-5. planner 는 이걸 보고
        구도를 참고하지만 요소는 이 디자인의 것만 쓴다.</p>
    </div>
  </div>
</section>""")

for i, t in enumerate(A["turns"]):
    plan = t["plan"]
    chosen = t["judge"].get("chosen", 0)
    mode = t["judge"].get("mode", "")
    identical = mode == "identical_candidates"
    els = plan["elements"]
    els_s = (", ".join(str(x) for x in els) if len(els) <= 8
             else f"{els[0]}, {els[1]}, … , {els[-1]}  ({len(els)}개)")
    rat = plan.get("rationale") or {}
    why = "".join(f'<div><b>{WHY_KO.get(k, k)}</b><span>{esc(v)}</span></div>'
                  for k, v in rat.items() if v)
    cands = "".join(
        f'<div class="cand{" pick" if k == chosen and not identical else ""}">'
        f'<img src="{c}" alt="candidate {k}">'
        f'<div class="cap"><span>cand {k}</span><span>{"채택" if k == chosen else ""}</span></div></div>'
        for k, c in enumerate(t["cands"]))
    if identical:
        jbody = ('<p style="font-size:13px;color:var(--muted)">후보 3개가 완전히 동일해서 '
                 'judge 를 호출하지 않았다. 요소가 하나뿐이라 세 번 샘플링해도 같은 배치가 나왔다.</p>')
    else:
        jbody = (pane(t["judge_raw"], "sm") +
                 f'<p style="font-size:12.5px;color:var(--muted);margin-top:7px">'
                 f'judge 는 후보를 1 부터 센다 — <span class="mono">choice {chosen+1}</span> 이 '
                 f'코드의 <span class="mono">cand {chosen}</span>. 서로 다른 후보 {t["distinct"]}개.</p>')
    S.append(f"""
<section>{rail(f"turn {i}")}
  <div class="eyebrow">turn {i} · group {plan['group_id']} · {esc(plan['role'])}</div>
  <h2>{esc(ROLE_KO.get(plan['role'], plan['role']))} — element {esc(els_s)}</h2>
  <div class="strip"><div class="lbl">이 turn 에 배치할 요소 {len(t['group'])}개</div>
    <div class="thumbs">{group_thumbs(t['group'])}</div></div>
  <div class="cols c3">
    <div class="card planner"><header><span class="dot"></span><h3>planner</h3></header>
      <p style="font-size:13px;margin-bottom:4px">{esc(plan['layout_instruction'][:300])}</p>
      <div class="why">{why}</div>
    </div>
    <div class="card predictor"><header><span class="dot"></span><h3>predictor · 후보 3</h3></header>
      <div class="cands">{cands}</div>
      {pane(t['accepted'][:340], "sm")}
    </div>
    <div class="card judge"><header><span class="dot"></span><h3>judge → 다음 캔버스</h3></header>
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
  <div class="eyebrow">대화는 쌓인다</div>
  <h2>turn 3 을 답할 때 앞의 세 turn 을 전부 다시 본다</h2>
  <p class="lede">두 모델 모두 매 turn 이전 대화 전체를 접두로 갖는다. 이미지도 함께 쌓여서,
    k 번째 <span class="mono">&lt;image&gt;</span> 자리에 k 번째 이미지가 대화 전체에 걸쳐 대응한다.</p>
  <div class="cols c2">
    <div class="card">
      <table>
        <tr><th>turn</th><th>대화 turn</th><th style="color:var(--planner)">planner 토큰</th>
            <th style="color:var(--planner)">이미지</th>
            <th style="color:var(--predictor)">predictor 토큰</th>
            <th style="color:var(--predictor)">이미지</th></tr>
        {rows}
      </table>
      <p class="note" style="margin-top:12px">predictor 의 이미지가 turn 2 에서 29 → 49 로 뛰는 것은
        그 turn 이 이미지 요소 19개를 한꺼번에 배치하기 때문이다.</p>
    </div>
    <div class="card"><header><h3>predictor 가 turn 3 에 실제로 받는 문자열 (끝부분)</h3></header>
      {pane(A['turns'][3]['predictor_prompt'][-850:])}
      <p class="note" style="margin-top:10px">
        저장된 <span class="mono">predictor_prompt.txt</span> 는 그 turn 의 새 메시지만 담는다.
        모델이 받는 것은 앞 turn 전체가 붙은 8,757자다.</p>
    </div>
  </div>
  <p class="note">채택된 후보만 히스토리에 들어간다 — 버려진 두 후보와 judge 의 판단은 남지 않는다.
    그래서 predictor 는 자기가 확정한 배치만 기억한다.</p>
</section>""")

S.append(f"""
<section>{rail("03")}
  <div class="eyebrow">결과</div>
  <h2>4 turn 뒤의 캔버스와 정답</h2>
  <div class="cols c2">
    <div class="card"><header><h3>파이프라인 출력</h3></header>
      <div class="shot"><img src="{A['final']}" alt="pipeline output"></div></div>
    <div class="card"><header><h3>GT — 큐레이션된 정답 렌더</h3></header>
      <div class="shot"><img src="{A['gt']}" alt="ground truth"></div></div>
  </div>
  <p class="note">요소 24개를 모두 배치했고 그룹 구성과 순서도 GT 와 같은 구조를 따랐다.
    남는 차이는 텍스트 블록의 크기와 위치 — 이 파이프라인에서 가장 자주 어긋나는 지점이다.</p>
</section>""")

body = "\n".join(S) + f"""
<footer>
  design <span class="mono">{esc(M['design_id'])}</span> · test split ·
  run <span class="mono">PIPELINE_TEST/run2</span><br>
  모든 이미지와 프롬프트, judge 출력은 실제 실행 산출물이며 재구성하거나 손대지 않았다.
</footer>"""

open(OUT, "w").write(f'<title>Four Turns to a Poster</title>\n<style>{CSS}</style>\n{body}\n')
print(f"{OUT}  ({os.path.getsize(OUT)/1e6:.2f} MB)")

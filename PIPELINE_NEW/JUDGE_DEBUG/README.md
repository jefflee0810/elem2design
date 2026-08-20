# JUDGE_DEBUG — judge 프롬프트만 따로 실험하기

이미 끝난 파이프라인 실행 결과에서 **judge 가 판단해야 했던 순간들**을 그대로 꺼내와, 프롬프트만
바꿔가며 다시 물어보는 도구다. planner 도 predictor 도 다시 돌리지 않는다 — 프롬프트 한 번 고치는
비용이 **API 호출 1회**다.

```
JUDGE_DEBUG/
  cases.py               실행 결과 → (디자인, turn) 케이스 로딩
  backends.py            vLLM / OpenAI 를 같은 인터페이스로
  actions.py             응답 파싱 · 수정 적용 · 재렌더
  judge_debug.py         CLI: 프롬프트 하나를 N 케이스에 돌리고 요약
  serve_judge_debug.py   브라우저: 프롬프트 고치고 → Run → 그림 확인
  prompts/*.txt          프롬프트들 (여기에 계속 추가하면 된다)
```

---

## 바로 써보기

### 1. 브라우저에서 한 케이스씩 (프롬프트 만들 때)

```bash
bash PIPELINE_NEW/servers/run_judge.sh --gpus 2 --port 18011     # 판사 모델
source setup_env.sh
python PIPELINE_NEW/JUDGE_DEBUG/serve_judge_debug.py --port 8620
```

왼쪽에 프롬프트가 편집 가능한 상태로 열린다. 케이스를 고르고 **Run** 을 누르면 오른쪽에 후보들과
judge 의 답, 그리고 judge 가 뭔가를 고쳤으면 **고치기 전/후 렌더가 나란히** 나온다.
**Save + Run** 은 지금 프롬프트를 `prompts/` 에 덮어쓴 뒤 실행한다.

### 2. CLI 로 여러 케이스 (프롬프트 비교할 때)

```bash
python PIPELINE_NEW/JUDGE_DEBUG/judge_debug.py --prompt 01_choose.txt --limit 30
python PIPELINE_NEW/JUDGE_DEBUG/judge_debug.py --prompt 03_choose_and_fix.txt --limit 30
```

같은 케이스를 GPT 로:

```bash
export OPENAI_API_KEY=...
python PIPELINE_NEW/JUDGE_DEBUG/judge_debug.py --prompt 03_choose_and_fix.txt \
    --backend openai --model gpt-5 --limit 30
```

### 브라우저에서 OpenAI 모델 쓰기

키를 주고 띄운 뒤, 화면에서 backend 를 `openai` 로 바꾸고 모델 이름을 넣으면 된다.

```bash
export OPENAI_API_KEY=sk-...
python PIPELINE_NEW/JUDGE_DEBUG/serve_judge_debug.py --port 8620
#   또는 export 없이:  --openai-key sk-...
```

기동 로그에 `[judge-lab] openai backend: key present` 가 찍히면 준비된 것이다. 화면에서:

1. backend 드롭다운 `vllm` → `openai`
2. 모델 칸에 이름 (`gpt-5` 가 자동으로 채워진다. 비워두면 안 된다 — vLLM 과 달리 서버에 물어볼 수
   없다)
3. vLLM URL 칸은 자동으로 비활성화된다
4. Run

키가 없으면 스택 트레이스 대신 **안내 문구**가 오른쪽에 뜬다. vLLM 서버는 켜져 있지 않아도 되고,
같은 프롬프트를 backend 만 바꿔가며 두 모델에 번갈아 물어볼 수 있다.

**reasoning 모델은 예산을 생각과 답에 나눠 쓴다.** 생각이 다 써버리면 `content` 가 **빈 문자열**로
오고 `finish_reason` 이 `"length"` 다 — 화면에는 raw reply 가 안 보이니 클라이언트가 고장난 것처럼
보이는데, 실제로는 예산 문제다. 두 가지로 막는다.

- `max_tokens`(화면의 max tokens)는 **답변 예산**으로 두고, 생각용으로 `REASONING_HEADROOM`
  (기본 4096)을 얹어 `max_completion_tokens` 로 보낸다. 후보 고르는 답은 JSON 한 줄이라 수십
  토큰이면 되고, 나머지는 전부 생각이다.
- `reasoning_effort: "low"` 를 같이 보낸다. 후보 중 하나 고르기는 유도 과정이 아니라 지각 작업이라
  낮은 노력으로 충분하다. 이 손잡이가 없는 모델이면 `_adapt` 가 떼고 재시도한다.

그래도 비어 오면 **왜 비었는지**를 보여준다 — `finish_reason`, 프롬프트/완성 토큰, 그중 reasoning
토큰이 표로 뜬다. 그때는 max tokens 를 올리거나 비-reasoning 모델을 쓰면 된다.

토큰 한도는 `max_completion_tokens` 로 보낸다 — 신형 모델이 `max_tokens` 를 거부한다.

`temperature` 는 일단 보내고, 거부당하면 **빼고 다시 보낸다**:

```
Unsupported value: 'temperature' does not support 0.0 with this model.
Only the default (1) value is supported.
```

reasoning 계열은 기본값(1)만 받는데, 어느 모델이 그런지는 모델 목록보다 빨리 바뀐다. 그래서
허용 목록을 들고 있는 대신 서버가 거부하면 그 필드를 떼고 재시도한다(`Backend._adapt`). 무엇을
뺐는지는 `decision.json` 의 `dropped_fields` 에 남는다. 브라우저에서 openai 를 고르면 temperature
칸이 `1.0` 으로 바뀌는데, 왕복 한 번을 아끼려는 것뿐이고 0 으로 둬도 결과는 나온다.

이미지는 vLLM 과 같은 개수·해상도로 보낸다. **자산이 많은 turn 은 요청이 커지므로**(요소별 자산 +
캔버스 + 후보 전부) 과금 전에 `judge_debug.py --limit 1` 로 한 케이스만 재보는 편이 좋다 —
`decision.json` 의 `tokens` 에 실제 사용량이 남는다.

결과는 `JUDGE_DEBUG/OUT/<프롬프트이름>__<백엔드>/` 에 케이스별로 쌓이고, `summary.jsonl` 하나로
요약된다. 프롬프트 두 개 비교는 요약 파일 두 개의 diff 다.

---

## 케이스란

한 turn 에서 judge 가 봤어야 할 전부:

| | |
|---|---|
| `plan` | planner 의 `turn_plan` (role, elements, rationale, layout_instruction) |
| `previous_canvas` | 이 turn 직전의 캔버스 |
| `candidates` | 후보 렌더 PNG **와** 그걸 만든 element JSON |
| `accepted_text` | 원래 실행이 이 turn 에 확정한 것 |
| `original_choice` | 원래 judge 가 고른 번호 (`cand_*.png` 기준 절대 인덱스) |
| `original_pool` | 원래 실행이 judge 에게 보인 후보들 — `run_labels_were_shifted` 참고 |

`judge_debug.py`(CLI)는 기본적으로 **후보가 2개 이상이고 서로 다른** turn 만 준다. 후보가 바이트
단위로 같은 turn(배경 하나 놓는 첫 턴 등)은 프롬프트를 어떻게 바꿔도 알려주는 게 없다.
`--all-turns` 로 포함시킬 수 있다.

브라우저는 다르다 — **후보가 2개 이상인 turn 을 전부** 나열한다(`cases.list_cases`). 목록에 필요한
건 `judge.json` 하나와 파일 이름뿐이라, turn 당 json 을 10개씩 여는 `iter_cases` 를 쓰지 않는다.
396 디자인 / 1,597 turn 을 **0.06초**에 읽는다. 예전에는 400개로 잘라놓고도 느렸고 잘렸다는 표시도
없어서 나머지가 없는 것처럼 보였다. `--limit N` 으로 다시 자를 수 있다.

---

## 프롬프트에서 쓸 수 있는 슬롯

| 슬롯 | 내용 |
|---|---|
| `$canvas_width` `$canvas_height` | 캔버스 크기 (px) |
| `$current_group` | `turn_plan` 을 pretty-print 한 JSON |
| `$target_group_elements` | `element 16: kind=text, text="..."` 목록. 이미지 요소는 `asset=<image>` 로 **그림 슬롯을 연다** |
| `$candidate_block` | `[CANDIDATE k]` + 후보마다 `<image>` |
| `$candidate_elements` | 후보별 raw element JSON (숫자까지 보게 할 때) |
| `$accepted_elements` | 원래 실행이 확정한 element JSON |
| `$previous_canvas_block` | `[CANVAS BEFORE THIS TURN]` + `<image>`. turn 0 이면 **빈 문자열**이라 슬롯도 안 생긴다. 딸린 프롬프트들은 파이프라인과 같이 `$candidate_block` **바로 앞**에 둔다 — judge 가 무엇과 비교하는지 먼저 보게 |
| `$group_assets_block` | `[ELEMENT k ASSET]` + 이미지 요소별 `<image>` — 인벤토리 대신 별도 블록으로 보여줄 때 (둘 다 쓰면 블록이 이기고 인벤토리는 슬롯을 안 연다) |
| `$n_candidates` `$max_candidate` | N, N-1 |

`<image>` 는 프롬프트에 **나타나는 순서대로** 실제 그림으로 치환된다.

템플릿이 `$previous_canvas_block` 을 아예 안 쓰면 그림을 잃지 않도록 맨 앞에 붙여주지만, 그러면
프롬프트 첫 줄이 캔버스가 되어 읽기 이상해진다. **직접 넣어서 위치를 정하는 편이 낫다.**

> **`<image>` 를 손으로 쓰지 말 것.** 위 슬롯들만 쓰면 된다. 내부적으로는 키 있는 마커
> (`<image:cand:0>`)로 주소지정하므로 블록 순서를 바꿔도 그림이 따라가고, 맨손 `<image>` 는
> 어디에 붙일지 알 수 없어 **예외로 거부**한다. 왜 이렇게까지 하는지는 아래 참고.

---

## judge 가 돌려줄 수 있는 것

프롬프트를 바꾸는 것만으로 세 단계까지 갈 수 있다. 파싱·적용은 `actions.py` 가 다 처리한다.

```jsonc
{"choice": 0, "reason": "..."}                          // 고르기만 (파이프라인과 동일)
{"choice": 0, "reason": "...", "edits": [...]}          // 고른 뒤 숫자를 고침
{"choice": 0, "reason": "...", "plan": {...}}           // 고른 뒤 plan 을 고쳐 씀
```

**`edits` 는 부분 수정이다.** `index` 와 바꿀 필드만 주면 나머지 필드는 그대로 유지된다. 이게
중요한 이유: judge 에게 element 를 통째로 다시 쓰게 하면 `font`/`color`/`order` 를 빠뜨리기 쉽고,
속성이 빠진 텍스트 요소는 렌더러 스키마가 **조용히 버린다**.

안전장치:

- 수정 가능한 필드만 받는다 (`left top width height font_size angle text_align letter_spacing
  line_height capitalize font color order`) — `text` 나 element 추가/삭제는 불가
- 그 후보에 없는 `index` 는 건너뛰고 로그에 남긴다
- 무엇이 무엇으로 바뀌었는지 `decision.json` 의 `edits_applied` 에 전부 기록된다

수정이 적용되면 **그 turn 만 다시 렌더한다.** 이전 turn 들은 원래 실행의 `accepted.txt` 를 그대로
재생하므로, 원본 그림과 달라지는 부분은 이 turn 뿐이다. (검증: 수정 없이 재렌더하면 원본
`cand_0.png` 와 **픽셀 단위로 일치**한다.)

`plan` 패치는 지금은 기록만 한다 — plan 을 바꾸면 predictor 를 다시 돌려야 해서, 어디까지 갈지
정하신 뒤에 연결하는 게 맞다.

### `order` 는 judge 에게 global 로 간다

predictor 가 쓰는 `order` 는 **group 안의 rank** 라 매 turn 0 부터 다시 시작한다. judge 에게는 이게
쓸모가 없다 — 제목의 `order: 0` 이 두 turn 전에 놓인 사진보다 위인지 아래인지 아무것도 말해주지
않는데, 정작 프롬프트는 "hidden by another element → likely an `order` problem" 을 진단하라고
시킨다. 그래서 프롬프트에 들어가는 모든 element JSON 은 **디자인 전역 z rank** 로 다시 매겨진다
(0 = 맨 뒤). 이미 global 로 예측하는 run 은 그대로 둔다 (`run_config.json` 의 `order_mode` 로 판단).

**읽는 방향(group → global)은 무손실이다.** global rank 는 group 모드가 이미 그리는 순서에서의
위치일 뿐이라 (turn, group rank) 로 유일하게 정해진다. 프롬프트에 넣는 건 항상 안전하다.

judge 가 `order` 를 고치면 그건 **그 위치로 이동**이고 나머지는 자동으로 한 칸씩 밀린다.
**렌더는 언제나 새 global order 로, GLOBAL 모드로 다시 그린다.** 특수 처리가 아니라 상위 호환이다 —
아무것도 안 고쳤을 때 group 모드 렌더와 **픽셀 단위로 동일**한 것을 60 개 후보로 확인했다. 그래서
judge 가 요청한 이동은 turn 을 넘든 말든 그림에 그대로 나온다.

`group_order` 는 **predictor 를 위해서만** 따로 뽑는다. 학습된 형식이 group 내 rank 이기 때문이다.

**여기 한 군데만 손실이 있다.** group 모드 렌더러는 각 turn chunk 안에서만 정렬하고 chunk 를 turn
순서로 쌓아서, 한 turn 의 element 들은 global z 에서 **연속된 band** 를 차지한다. 즉 group 내 rank
로는 "이전 turn 의 element 보다 먼저 그려라" 를 말할 수 없다. 실측
(`..._retrieve_1st_temp_1.0`, 298 turns / 822 elements):

- element 1 개짜리 turn 이 **113/298 (38%)** — group rank 가 늘 0
- band 를 안 벗어나고 갈 수 있는 z 위치가 **평균 16.3%** (중앙값 11.1%)

이건 **그림이 아니라 숫자에만** 해당한다. 그림은 global 로 그리니까 항상 맞다. 다만 그 경우
predictor 가 읽는 group rank 가 그 이동을 담지 못하므로 `zorder.unreachable` 에
`{element: {asked, got}}` 로 남기고 브라우저에 회색 주석으로 띄운다.

order edit 은 **이전 turn 에 놓인 element 에도** 걸 수 있다 (프롬프트가 그렇게 허용한다). 그 경우
이전 turn 들의 group order 까지 다시 매겨진다.

`edit` 과 `retry_with_feedback` 은 프롬프트 06 에서 배타적인 action 이고 `parse_response` 가 retry
일 때 edits 를 비우기 때문에, **order 를 고치면서 동시에 predictor 를 다시 돌리는 경우는 없다.**
retry 는 언제나 그 실행의 `accepted.txt` / `canvas.png` 를 그대로 재생한다. 둘을 같이 내는 프롬프트를
쓰게 되면 재생할 대화와 canvas 를 다시 만들어 주는 코드가 그때 필요해진다.

### `retry_with_feedback` — predictor 를 실제로 다시 돌린다

`06_choose_and_refine_full_context.txt` 는 네 번째 선택지를 준다: **plan 은 맞았는데 predictor 가
제대로 실행하지 못했다**. 이때 judge 는 고쳐 쓴 `layout_instruction` 하나만 돌려준다.

```jsonc
{"choice": 0, "reason": "...", "action": "retry_with_feedback",
 "retry_reason": "제목이 사진을 계속 덮는다",
 "layout_instruction": "<원래 전략 + 실패한 제약을 더 명시적으로>"}
```

`group_id` / `role` / `elements` / `rationale` 은 그대로 재사용되므로 모델이 되풀이할 이유가 없다
(옛 형식의 `reinforced_plan` 통짜 응답도 계속 파싱된다).

이건 plan 이 아니라 **predictor 에 대한 주장**이라서, 맞는지 보려면 predictor 에게 다시 물어보는
수밖에 없다. `--retry-gpu N` 을 주고 서버를 띄우면 체크박스가 활성화되고, 이 액션이 나올 때
predictor 를 다시 돌린다.

```bash
python PIPELINE_NEW/JUDGE_DEBUG/serve_judge_debug.py --retry-gpu 5
```

**predictor 가 받는 것은 처음과 똑같다.** 앞 turn 들은 그 실행의 `accepted.txt` / `canvas.png` 로
재생되므로 대화도 이미지도 동일하고, 이번 turn 의 `layout_instruction` 한 줄만 다르다. 그래야 결과가
달라졌을 때 그게 instruction 때문이라고 말할 수 있다. (검증: 재구성한 프롬프트를 원래
`predictor_prompt.txt` 와 비교하면 instruction 을 되돌려 놓았을 때 **완전히 일치**하고, 원래 예측을
그대로 먹이면 렌더가 그 실행의 `canvas.png` 와 **픽셀 단위로 일치**한다.)

- 모델은 **처음 요청할 때만** 로드된다 (8B, ~1분). 체크박스를 안 켜면 GPU 를 아예 안 쓴다.
- 후보 수 / 온도는 폼에서 조절한다 (기본 5개, 1.0).
- 결과는 `OUT/lab/<design>/<turn>/retry/` 에 `retry_cand_*.png` 와 `retry.json` 으로 남는다.
- CLI 로도 쓸 수 있다:

```bash
python PIPELINE_NEW/JUDGE_DEBUG/retry.py --gpu 5 \
    --run /data/jaeho/jaeho/RESULTS/PIPELINE_TEST/qwen3_vl_pixel \
    --design 5888ce6395a7a863ddcc242b --turn turn_02 \
    --instruction "제목과 사진 사이에 최소 24px 여백을 둘 것"
```

---

## 백엔드

| | vLLM | OpenAI |
|---|---|---|
| 인증 | 없음 | `OPENAI_API_KEY` 또는 `--openai-key` |
| thinking | `enable_thinking=False` 를 붙인다 — Qwen3.5 는 안 그러면 `<think>` 안에서 토큰을 다 쓰고 빈 문자열을 돌려준다 | 해당 없음 (이 키를 보내면 400) |
| 토큰 한도 | `max_tokens` | `max_completion_tokens` (신형 모델은 옛 이름을 거부) |

둘 다 stdlib `urllib` 로만 부른다. 프롬프트 하나 해보자고 `openai` 패키지를 `e2d` 에 깔 이유가 없다.
요청이 실패해도 예외를 던지지 않고 `error` 를 담아 돌려준다 — 30 케이스 중 하나가 타임아웃 났다고
전체가 죽으면 안 된다.

### 후보 번호 매기기 — lab 과 파이프라인이 다르다

lab 은 `[CANDIDATE k]` 를 항상 **`cand_k.png`** 로 붙인다. 저장된 프롬프트를 읽고 그대로 파일을 열면
된다.

`run_pipeline` 은 다르다. coverage 게이트를 통과한 후보만 judge 에게 보이고, **pool 안에서의 위치**로
번호를 매긴다:

```python
pool = [i for i, c in enumerate(parsed) if c.coverage >= best_cov]   # 절대 인덱스
rel, _ = judge.choose(..., [renders[i] for i in pool])               # judge 는 pool 기준
chosen = pool[rel]                                                   # 다시 절대로
```

`chosen` 은 제대로 되돌아오므로 **파이프라인 동작은 맞다.** 다만 pool 이 걸러졌을 때
`judge_prompt.txt` 의 `[CANDIDATE 1]` 은 `cand_1.png` 가 아니다. 실측하면 드물다 —
`qwen3_vl_pixel` 1,561 turn 중 **2건 (0.1%)**:

```
5952751995a7a863 turn_00  pool=[0,1,2,4]  -> [CANDIDATE 3] 은 cand_4.png
5cb89d62adbc7960 turn_01  pool=[0,2,3]    -> [CANDIDATE 1] 은 cand_2.png
```

`judge.json` 에 `label_to_candidate` 를 남기도록 했고, lab 은 그런 케이스를 `run_labels_shifted`
로 표시한다(CLI 에서 `?` 로 뜬다). 그 turn 은 원래 실행과 lab 이 서로 다르게 번호 매긴 그림을 두고
물어본 것이라 **`original_choice` 와 직접 비교하면 안 된다.**

---

## judge 가 받는 이미지

**element 별 자산 이미지 + 이 turn 직전의 캔버스 + 후보들.** 이 셋이다.

`$target_group_elements` 의 이미지 요소 줄은 `element 22: kind=image, asset=<image>` 로 **실제 그림
슬롯**을 연다 — predictor 가 받는 것과 같은 그림이다. judge 가 "이 요소가 빠졌다" 와 "놓이긴 했는데
너무 작다" 를 구분하려면 원본 자산을 봐야 한다.

프롬프트 안에서 슬롯이 나오는 **순서대로** 그림이 채워진다. 블록 위치를 바꾸면 그림 순서도 따라
바뀐다(테스트로 확인).

### 여기서 찾은 파이프라인 버그

슬롯은 열려 있었는데 **아무도 자산 그림을 넣어주지 않았다.** `judge_client.choose()` 는
`이전 캔버스 + 후보` 만 이미지 리스트에 담았다. 슬롯은 텍스트 순서대로 채워지므로, 자산 슬롯이
A 개면 **모든 그림이 A 칸씩 밀린다.**

A=1 인 경우:

```
asset=<image>              ← 이전 캔버스
[CANVAS BEFORE THIS TURN]  ← cand_0
[CANDIDATE 0]              ← cand_1
[CANDIDATE 1]              ← cand_2
[CANDIDATE 2]              ← cand_3
[CANDIDATE 3]              ← cand_4
[CANDIDATE 4]              ← (그림 없음)
```

A 가 후보 수 이상이면 **후보 그림이 전부 자산 슬롯으로 들어가고 후보 슬롯은 하나도 못 받는다.**
저장된 프롬프트 1,561개를 그대로 재생해 센 결과:

| 자산 슬롯 A | turn 수 | 그림을 받은 후보 수 (N=5) |
|---|---|---|
| 1 | 487 | 4 |
| 2 | 231 | 3 |
| 3 | 112 | 2 |
| 4 | 66 | 1 |
| **5 이상** | **150** | **0** |

```
judge 를 호출한 turn                1,561
자산 슬롯이 있던 turn               1,046  (67.0%)
  후보가 그림을 하나도 못 받음        150  (전체의 9.6%)
  자기 렌더를 본 후보 슬롯              0  ← 1,046 turn 전부에서 단 한 칸도 없음
```

마지막 줄이 핵심이다. **`[CANDIDATE k]` 라벨이 `cand_k.png` 와 짝지어진 적이 한 번도 없다.**
judge 가 `"choice": 2` 라고 답했으면 실제로 보고 있던 그림은 `cand_3` 이다. 즉 그 1,046 turn 의
선택은 그림에 대해서는 의미가 없다.

고친 곳:

- `PIPELINE_NEW/judge_client.py` — `choose(..., asset_paths=[...])` 를 받아 자산 그림을 **맨 앞**에
  넣는다(프롬프트에서 인벤토리가 캔버스·후보보다 먼저 나오므로). 슬롯 수와 이미지 수가 어긋나면
  요청을 **보내지 않고** `mode="slot_mismatch"` 로 돌려준다.
- `PIPELINE_NEW/run_pipeline.py` — 그룹의 이미지 요소 자산 경로를 element 순서대로 넘긴다.
- `JUDGE_DEBUG` — 그림을 위치가 아니라 **키 있는 마커**(`<image:asset:22>`, `<image:cand:0>`)로
  주소지정하고, 렌더된 텍스트를 훑어 마커 순서대로 이미지를 모은다. 순서를 코드가 가정하지 않으니
  템플릿을 어떻게 배치해도 어긋나지 않는다. 손으로 쓴 `<image>` 는 **거부**한다.

**기존 judge 결과(`judge.json` 의 `chosen`)는 이 상태에서 나온 값이다.** 새 프롬프트와 비교할 때
baseline 으로 쓰면 안 되고, `01_choose.txt` 를 고쳐진 코드로 한 번 돌려 다시 만들어야 한다.

## 딸려 있는 프롬프트들

| 파일 | 무엇이 다른가 |
|---|---|
| `01_choose.txt` | 파이프라인 현재 프롬프트. 그림만 보고 고른다 |
| `02_choose_with_numbers.txt` | `$candidate_elements` 를 추가 — 좌표를 직접 보고 판단 |
| `03_choose_and_fix.txt` | 고른 뒤 `edits` 로 고칠 수 있다. 최소 수정을 강하게 유도 |
| `04_choose_with_assets.txt` | 자산을 인벤토리가 아니라 별도 블록으로 크게 보여주고, 잘림·비율 왜곡을 그것과 대조하게 한다 |

새 프롬프트는 `prompts/` 에 파일로 추가하면 CLI 와 브라우저 양쪽에서 바로 잡힌다.

# PIPELINE_NEW — planner / predictor / judge 인터리브 파이프라인

한 turn 에 group 하나씩, planner 와 predictor 가 맞물려 도는 레이아웃 생성 파이프라인.

```
turn t:  planner(대화)  ──► turn_plan (group 1개)
             │
             ▼
         predictor(대화) ──► N개 샘플 ──► N장 렌더
             │
             ▼
         judge(plan, N장) ──► 1장 선택
             │
             ▼
         선택된 캔버스가 다음 turn 의 planner·predictor 입력
                                        (남은 요소가 없을 때까지)
```

planner 가 자기 계획이 실제로 어떻게 그려졌는지 보고 다음 계획을 세운다는 점이 기존 구조와 다르다.
기존에는 plan 을 한 번에 다 만들고 predictor 가 그것을 순서대로 실행했다.

---

## 1. 구성 — 프로세스 3개, env 2개

| 역할 | 모델 | env | GPU | 형태 |
|---|---|---|---|---|
| planner | Qwen3-VL-8B + LoRA + vision merger | `jaeho_qwen` | 4 | HTTP 서버 :18010 |
| predictor | Qwen3-VL-8B + LoRA (기본) | `jaeho_qwen` | 5 | orchestrator 안에서 in-process |
| judge | Qwen3.5-27B | `e2d_junhwan` | 6,7 | vLLM OpenAI 서버 :18011 |

planner 와 predictor 는 같은 env 를 쓴다. judge 만 따로인 이유는 **vllm 0.23.0 이
`torch==2.11.0` 을 고정하고 `transformers 5.3.*` 을 명시적으로 배제**하는데, 그 5.3.0 이 정확히
predictor 가 필요로 하는 버전이기 때문이다. 별도 프로세스·별도 GPU 에 HTTP 로만 붙으므로 운영상
불편은 없다. judge 는 OpenAI 프로토콜이라 `--judge-url` / `--judge-model` 만 바꾸면 외부 API 로
교체된다.

predictor 는 백엔드가 둘이다.

| | `qwen` (기본) | `llava` |
|---|---|---|
| 모델 | Qwen3-VL-8B + LoRA | LLaVA-Llama-3.1-8B + LoRA |
| env | `jaeho_qwen` (transformers 5.3.0) | `e2d` (transformers 4.44.2) |
| 좌표 | **픽셀** (`"left":216`) | **pos token** (`"left":"pos_40"`) |
| 세션 | `predictor_session_qwen.py` | `predictor_session.py` |

이 둘은 한 env 에 못 올린다 — `llava_llama.py` 의 `forward` 가 5.x 에서 사라진
`return_dict`/`output_attentions` 를 `super().forward` 로 넘긴다.

좌표 형식이 달라도 **파싱·렌더는 분기가 없다**. `parsing._clamp_pos` 가 숫자를 그대로 통과시키고
`unmap_pos_tokens` 는 문자열에 `pos_` 가 없으면 no-op 이다.

모델을 바꾸는 방법과 Qwen predictor 를 새로 붙일 때 맞춰야 하는 것들은 **`MODELS.md`** 에 있다.

---

## 2. 실행

judge 서버만 미리 띄우면 되고, planner 는 파이프라인이 알아서 띄우고 끝나면 내린다.

```bash
# judge 서버 (한 번만, 로딩 수 분). 9B 는 --gpus 6 하나로 충분하다.
bash PIPELINE_NEW/servers/run_judge.sh \
    --model /data/jaeho/huggingface/hub/models--Qwen--Qwen3.5-27B --gpus 6,7 &

conda activate jaeho_qwen
cd /home/cvlab19/project/jaeho/elem2design
python PIPELINE_NEW/run_pipeline.py \
    --split test --first-n 4 --n 5 \
    --order-mode group \
    --planner-gpu 4 --predictor-gpu 5 \
    --judge-model qwen3.5-27b-judge \
    --out-dir /data/jaeho/jaeho/RESULTS/PIPELINE_TEST/run6
```

`--judge-model` 은 서버가 실제로 서빙하는 이름이어야 한다(`run_judge.sh` 가 모델 경로에서 만든다:
`models--Qwen--Qwen3.5-27B` → `qwen3.5-27b-judge`). 틀리면 시작 시점에 죽는다.

**`--order-mode` 는 predictor 체크포인트와 짝이다** — 아래 「`--order-mode`」 참고. 현재 기본
체크포인트(`PIPELINE_NEW_PIXEL_SORTED_H/checkpoint-1420`)는 `group` 으로 돌려야 한다.

`CUDA_VISIBLE_DEVICES` 를 직접 export 할 필요가 없다 — `--predictor-gpu` 로 이 프로세스를 고정하고
planner 서버는 `--planner-gpu` 를 받아 별도 프로세스로 뜬다. planner 로그는 `<out-dir>/planner_server.log`
에 남고, 실행이 끝나거나 예외로 죽어도 서버는 정리된다.

이미 띄워둔 planner 를 재사용하려면 `--planner-url http://127.0.0.1:18010` 을 준다. 여러 실행을
연달아 돌릴 때는 매번 모델을 다시 로드하지 않아도 되므로 그 편이 빠르다.

**`conda run` 을 쓰면 안 된다** — `--n` 을 자기 `--name` 의 약자로 읽고 죽는다. `conda activate`
후 `python` 을 쓰거나 env 의 python 을 직접 부른다. `llava` 백엔드는 `e2d` 에서 돌린다.

### planner 가 왜 아직 별도 프로세스인가

planner 와 predictor 가 같은 env 를 쓰게 됐지만 한 프로세스에는 못 올린다. 두 체크포인트를 학습시킨
Qwen-VL-Series-Finetune 클론이 서로 달라서, **둘 다 최상위 `dataset` 패키지를 갖고 있고 내용이
다르다** — jaeho 쪽 `get_image_info` 는 `_pad_extreme_aspect` 를 먼저 돌리고 junhwan 쪽에는 그
함수가 아예 없다. 한 프로세스에 올리면 먼저 import 된 쪽이 다른 agent 의 이미지 전처리까지
결정해 버린다. 프로세스를 나눠 두면 각자 자기를 학습시킨 코드로 풀린다.

| 플래그 | 기본값 | 설명 |
|---|---|---|
| `--n` | 3 | turn 당 predictor 샘플 수 |
| `--predictor-backend` | qwen | `qwen` \| `llava` |
| `--predictor-model` | 백엔드 기본값 | predictor 체크포인트. qwen 기본값은 `PIPELINE_NEW_PIXEL_SORTED_H/checkpoint-1420` (→ `--order-mode group`) |
| `--planner-gpu` / `--predictor-gpu` | 4 / 5 | 각각 planner 서버와 이 프로세스의 GPU |
| `--planner-port` | 18010 | 자동 기동할 planner 서버 포트 |
| `--planner-url` | — | 주면 자동 기동 대신 그 서버를 쓴다 |
| `--planner-model` | — | `--planner-url` 과 함께 주면 `/health` 와 대조해 다르면 **중단** |
| `--judge-model` | qwen3.5-9b-judge | `/v1/models` 와 대조해 다르면 중단. 27B 를 띄웠으면 `qwen3.5-27b-judge` |
| `--order-mode` | global | `global` \| `group`. **체크포인트와 맞춰야 한다** (아래) |
| `--out-dir` | (필수) | turn 별 렌더·프롬프트·로그가 여기 쌓인다 |
| `--split` / `--ids` | test | 대상 샘플 |
| `--start` / `--first-n` | 0 / 전체 | **데이터셋 순서**로 건너뛰기·개수 제한 (알파벳 정렬 아님) |
| `--max-turns` | 요소 수 + 4 | 안전 상한 |
| `--predictor-temperature` / `--predictor-top-p` | 1.0 / 0.95 | 후보 다양성 |
| `--planner-retries` | 2 | plan 파싱 실패 시 재시도(2회차부터 temperature 0.7) |
| `--fill-missing` | center | 아무 후보도 배치 못 한 요소를 중앙에 합성 |
| `--fix-wrap` | off | `widen` 이면 폭이 좁아 wrap 이 망가뜨리는 텍스트 박스를 넓힌다 (아래) |
| `--wrap-threshold` | 1.15 | 그 판정 임계값. GT 는 1.0 을 안 넘는다 |
| `--resume` | off | `final.png` 있는 디자인 건너뜀 |
| `--intention-map` | — | `{design_id: intention}` json 으로 덮어쓰기 |

`--ids` 없이 돌리면 **`*_curated_final.json` 에 들어있는 순서**대로 처리한다(test 첫 샘플은
`5faaae28a637ee11e3f8dd9d`). 이 저장소의 다른 스크립트들이 전부 json 리스트를 그대로 슬라이스하므로
그것과 맞췄다 — 알파벳 정렬을 쓰면 `--first-n 100` 이 완전히 다른 100개를 고른다(실측: 겹치는 것 1개).

`cd` 가 repo 루트여야 한다 — `render()` 가 실패 시 `app/placeholder.png` 를 **상대경로**로 연다.

### 렌더러 플래그

| 플래그 | 기본 | 환경변수 |
|---|---|---|
| `--wrap-text` | on | `OPENCOLE_WRAP_TEXT` |
| `--extra-fonts` | on | `OPENCOLE_EXTRA_FONTS` |
| `--apply-opacity` | off | `OPENCOLE_APPLY_OPACITY` |

기본값 셋이 학습 캔버스와 같다. **바꾸면 모델이 학습 때와 다른 그림을 보므로** 의도적으로만 건드린다.
`--apply-opacity on` 은 예측 렌더에는 효과가 없다 — 모델이 opacity 를 내지 않아 항상 1.0 이 채워진다.
GT 를 원본에 충실하게 렌더할 때만 의미가 있다.

렌더러는 이 값을 **import 시점에 한 번** 읽어 모듈 상수로 굳히므로, 파이프라인은 argparse 보다 먼저
argv 를 훑어 opencole 이 로드되기 전에 적용한다(`_renderer_overrides` → `renderer_env.pin`).
실제 적용값은 시작할 때 `[renderer] {...}` 로 찍히고 `run_config.json` 에도 남는다.

### 기본값은 파이프라인이 고정한다

학습 캔버스는 `WRAP_TEXT=1`, `EXTRA_FONTS=1`, `APPLY_OPACITY=unset` 으로 렌더됐다
(`DATA_GENERATION_PIPELINE/runs/train_curated_final/launch_full_train_qwen27b*.sh`). 추론도 같아야
모델이 학습 때와 같은 그림을 본다. 세 값 그대로 고정한다.

`setup_env.sh` 는 프로파일마다 이 값을 다르게 export 하므로(예: `original` 은 `EXTRA_FONTS` 를 켜지
않아 폰트 5종이 Montserrat 로 폴백된다) 어떤 프로파일을 source 했는지에 결과가 좌우되면 안 된다.
그래서 `common/renderer_env.py` 가 opencole import 전에 값을 **덮어쓴다**. 실제 적용값은 시작 시
`[renderer] {...}` 로 찍히고 `run_config.json` 의 `renderer` 에도 남는다.

### `--fix-wrap` — 폭이 좁아 wrap 이 텍스트를 망가뜨리는 요소 넓히기

렌더러는 텍스트를 예측된 박스 **폭**에 맞춰 줄바꿈한다. 폭이 텍스트보다 좁으면 원래 없던 줄이
생기고, 그 요소는 예측된 박스보다 1.5~2배 높게 그려진다.

판단은 **두 단계**다.

1. **wrap 이 줄 수를 바꿨나** — 정확히 계산된다. 텍스트는 predictor 의 **입력**이므로(프롬프트에
   `text="WE DON'T HAVE\nANOTHER PLANET"` 이 그대로 들어간다) 예측된 폭으로 다시 줄바꿈해 세면
   된다. 휴리스틱 아님.
2. **그 줄이 의도된 것인가** — 1번으로는 알 수 없고, 이게 중요하다. 한 줄짜리를 세 줄로 흘리려는
   것은 **올바른** wrap 이다. 예측된 height 가 이걸 가른다:

   ```
   ratio = (예측 폭으로 wrap 했을 때의 잉크 높이) / (예측 height)
   ```

   흘릴 생각이었다면 그만큼 높은 박스를 예측했을 테고(ratio ≤ 1), 한 줄로 생각했다면 짧은 박스라
   넘친다.

**임계값은 GT 로 캘리브레이션했다.** `predictor_train_IG_order_pixel_sorted_h.json` 은 모든 height 가
wrap 후 잉크를 덮도록 만들어졌으므로, 그 ratio 분포가 "정상"의 정의다. 텍스트 요소 1,501개 실측:

| min | p50 | p90 | p99 | max |
|---|---|---|---|---|
| 0.533 | 0.946 | 0.987 | 0.995 | **0.998** |

`height = ceil(잉크) + 2` 라 **1.0 을 구조적으로 못 넘는다.** 그래서 추론에서 ratio > 1.0 은 그 자체로
학습 분포 밖이고, 기본 임계값 **1.15** 는 예측 노이즈만큼의 여유다(정상 요소는 실측 ~1.06 까지,
망가진 것은 1.5~2). GT 에서도 1.8% 는 wrap 이 줄을 바꾸는데 그 height 들은 이미 그걸 덮고 있다 —
2번 질문이 필요한 이유다.

```bash
python PIPELINE_NEW/run_pipeline.py ... --fix-wrap widen            # 기본은 off
python PIPELINE_NEW/run_pipeline.py ... --fix-wrap widen --wrap-threshold 1.15
```

**폭만 넓힌다. wrap 은 켜둔 채다.** 넓히면 텍스트가 (넓어진) 박스 **안**에 들어간다 — 박스 밖으로
넘치게 두는 것이 아니다. wrap 을 끄는 선택지는 넣지 않았다: opencole 은 clip 을 하지 않으므로
텍스트가 박스를 넘어 삐져나간다.

**얼마나 넓히나.** 텍스트를 원래 줄 구조(`\n`)대로 두고 **가장 긴 줄의 폭**을 재서 그만큼 +4px.
재는 함수는 `auto_line._text_width` — `wrap_to_box` 가 줄바꿈을 결정할 때 쓰는 바로 그 함수다.
(처음에 글리프 잉크 폭으로 쟀더니 아무 효과가 없었다. 잉크 폭은 side bearing 과 마지막 advance 를
빼므로 wrap 의 기준보다 좁다.)

**넓힌 뒤 다시 잰다.** `widen()` 이 폭을 바꾼 직후 같은 요소를 다시 `analyse` 해서
`ratio_after` / `wrap_changed_after` / `resolved` 를 `wrap_fix.json` 에 남긴다. 해결 안 된 게 있으면
콘솔에 `[wrap] N element(s) still wrapping after widening` 이 찍힌다. 가정하지 않고 확인한다 —
잉크 폭으로 재던 시절에는 이 확인이 없어서 아무도 눈치채지 못했다.

**모델 예측은 보존된다.**

| | 값 |
|---|---|
| `cand_*.txt` | 모델 원문 — **위젠 전** |
| predictor 대화 history (`session.accept`) | 모델 원문 — **위젠 전** |
| 렌더 · `accepted.txt` · 다음 turn 의 캔버스 | **위젠 후** |

즉 모델은 자기가 실제로 말한 것을 보고 다음 turn 을 이어가고, 화면과 judge 는 교정된 것을 본다.

- 후보를 **렌더하기 전**에 적용되므로 judge 는 교정된 그림을 비교한다
- 넓히기만 하고 좁히거나 옮기지 않으며, 캔버스를 넘으면 거기서 멈추고 `capped_at_canvas` 로 기록한다

실측 (test 12개 디자인, 같은 체크포인트로 on/off 각각 실행):

| | `--fix-wrap off` | `--fix-wrap widen` |
|---|---|---|
| 텍스트 요소 | 41 | 41 |
| wrap 이 줄을 바꾼 요소 | 5 (12%) | **0** |
| 폭이 좁아 flag | 4 | **0** |
| 의도된 wrap 이라 그대로 둠 | 1 | — |
| 박스가 캔버스를 넘음 | 1 | **0** |

넓힌 9개 전부 `wrap True→False`, ratio 도 전부 1.0 아래(GT 분포 안)로 들어왔다. 폭 증가는
+5~30% 수준이다. 그대로 둔 1건은 `'1st DAY OF WINTER'` (ratio 1.028) — height 가 이미 두 줄을
감안하고 있어 건드리지 않았다.

이미 끝난 실행을 점검만 하려면 `PIPELINE_NEW/wrap_check.py --run <out-dir>` 를 쓴다(렌더는 건드리지
않는다).

### `--order-mode` — z 순서를 어떻게 읽을 것인가

`render()` 는 예측 문자열에 **나타나는 순서대로** 그린다(`order` 필드는 element 스키마가 버린다).
그래서 z 는 렌더 전에 문자열을 정렬해서 강제해야 하는데, `order` 가 무엇을 뜻하는지가 **체크포인트마다
다르다**. `--order-mode` 로 고른다.

| 모드 | `order` 의 의미 | 정렬 방식 | 학습 데이터 | 체크포인트 |
|---|---|---|---|---|
| `global` (플래그 기본값) | 디자인 전역 z-rank | 누적 문자열 전체를 한 덩어리로 합쳐 정렬 | `predictor_train_*_pixel.json` | `PIPELINE_NEW_PIXEL/checkpoint-3124` |
| `group` | group 안에서의 rank (매 turn 0부터) | turn chunk 안에서만 정렬, chunk 순서는 유지 | `predictor_train_IG_order_pixel_sorted_h.json` | **`PIPELINE_NEW_PIXEL_SORTED_H/checkpoint-1420`** (현재 기본 predictor) |

플래그 기본값은 `global` 인데 **기본 체크포인트는 `group` 을 요구한다.** 둘이 어긋나도 에러가 나지
않으므로 `--order-mode group` 을 직접 주어야 한다. 맞는지 확인하는 법: `accepted.txt` 의 `order` 가
turn 마다 `0` 부터 다시 시작하면 group, 디자인 전체에서 한 번씩만 쓰이면 global 이다.

`global` 에서는 turn 경계가 z 정보를 담지 않는다. 실측하면 group 끼리 z 로 교차하는 일이
흔하다 — `qwen3_vl_pixel` 320개 기준 **요소의 36%(1242/3482), 디자인의 77%** 가 이미 캔버스에 놓인
무언가의 **아래로** 들어간다. 그래서 매 turn 누적 전체를 다시 정렬한다(실측 319/319 정렬 성공,
그중 297개는 실제로 순서가 바뀐다).

`group` 에서는 group 간 z 를 turn 순서가 정한다. 학습 데이터가 각 turn 을 이미 오름차순으로
내보내므로(80604/80604 turn 이 정확히 `0..n-1`) 사실상 예측 순서대로 그리면 되지만, 모델이 어쩌다
순서를 어겨도 z 가 뒤집히지 않도록 chunk 내 정렬은 그대로 적용한다.

두 모드는 `crello.util` 의 `reorder_elements_by_order_global` / `reorder_elements_by_order` 에
각각 대응한다. **틀린 모드를 골라도 캔버스는 그럴듯하게 나오고 레이어만 틀린다** — 조용히 잘못되는
종류라서 시작할 때 `[renderer] order mode: ...` 로 찍고 `run_config.json` 의 `order_mode` 에 남긴다
(같은 파일의 `order` 는 디자인 처리 순서라 무관하다).

`smoke.py --stage render` 에도 같은 플래그가 있고, 모드에 따라 **읽어들이는 GT json 도 함께 바뀐다** —
global-order GT 를 group 모드로 렌더하면(혹은 그 반대) 틀린 그림으로 통과해버리기 때문이다.

---

## 3. 프롬프트

`prompts/` 에 5개. 앞의 4개는 학습 데이터에서 그대로 가져온 것이고 임의로 고치면 안 된다
(`smoke.py --stage prompt` 가 학습 json 과 대조해서 검증한다).

| 파일 | 출처 | 플레이스홀더 |
|---|---|---|
| `planning_agent_w_retrieve_multiturn_first.txt` | POSTERGEN | `$title` `$intention` `$canvas_width` `$canvas_height` `$element_lines` `$retrieved_examples` |
| `planning_agent_w_retrieve_multiturn_continue.txt` | POSTERGEN | `$current_canvas_image` `$remaining_element_lines` |
| `predict_agent_multiturn_first.txt` | POSTERGEN (추출) | `$canvas_width` `$canvas_height` `$all_element_lines` `$retrieved_examples` `$current_group` `$target_group_elements` |
| `predict_agent_multiturn_continue.txt` | POSTERGEN (추출) | `$current_canvas_state` `$current_group` `$target_group_elements` |
| `judge_group_choice.txt` | 신규 작성 | `$canvas_width` `$canvas_height` `$current_group` `$target_group_elements` `$candidate_block` `$n_candidates` |

치환은 `string.Template` 이 아니라 **이름 긴 것부터 `str.replace`** 다(`$canvas_width` 가
`$canvas` 보다 먼저 소비되도록). `common/prompt_render.py:render_template`.

### element line 포맷 — planner 와 predictor 가 다르다

```
planner  first     {"element_id":0,"type":"image","source_asset":"image slot"} <image>
                   {"element_id":2,"type":"text","text":"Spring Clean"}
planner  continue  {"element_id":0,"type":"image","source_asset":"supplied in the first turn"}
                   (이미지 슬롯 없음 — continue turn 의 <image> 는 캔버스 1장뿐)
predictor 양쪽     element 0: kind=image, asset=<image>
                   element 2: kind=text, text="Spring Clean"
```

### judge 가 받는 이미지

**요소별 자산 이미지 + 이 turn 직전 캔버스 + 후보 전부.** 프롬프트에 슬롯이 나오는 순서와 같다:

```
[ELEMENTS IN THIS GROUP]
element 22: kind=image, asset=<image>   ← 이미지 요소마다 1장 (element 순서)
[CANVAS BEFORE THIS TURN] <image>       ← turn 0 이면 없음
[CANDIDATE 0] <image> ... [CANDIDATE N-1] <image>
```

`asset=<image>` 는 predictor 가 받는 것과 **같은 그림**이다. judge 가 "이 요소가 빠졌다" 와
"놓이긴 했는데 너무 작다" 를 구분하려면 원본 자산을 봐야 한다.

**이미지 몇 장까지 되나 — 상한이 둘이다.** 어느 쪽을 넘어도 **HTTP 400** 이고, 400 이면 판단 없이
후보 0 으로 폴백한다.

| | 무엇 | 넘기면 |
|---|---|---|
| 장수 | `--limit-mm-per-prompt` (`run_judge.sh` 기본 **64**, `--mm-limit` / `JUDGE_MM_LIMIT`) | 400 |
| 토큰 | `--max-model-len` (기본 **65536**, `--max-len`) ÷ 이미지당 토큰 | 400 |

`max_model_len` 은 `/v1/models` 가 알려주지만 **장수 상한은 알려주지 않는다.** 그래서 클라이언트는
`JUDGE_MM_LIMIT` 을 읽는다 — 런처와 같은 변수라 한 번 export 하면 양쪽이 맞는다.

**장수 상한만 크게 잡아도 소용없다** — 토큰 쪽에서 막힌다. Qwen3.5(patch 16, merge 2) 기준 이미지당
토큰은 `MAX_SIDE` 가 정한다:

| `MAX_SIDE` | 이미지당 토큰 (3:4) | 64k 에 들어가는 장수 |
|---|---|---|
| 384 | 108 | ~580 |
| 512 | 192 | ~330 |
| **768 (기본)** | **432** | **~145** |
| 1024 | 768 | ~82 |

**`--max-model-len` 을 65536 으로 잡은 이유**: 27B 는 64층 중 **16층만 full attention**(나머지는
linear)이라 KV 가 토큰당 64KB 뿐이다. 2×48GB, util 0.85 에서 실제로 뜨는 KV 풀이 **375,137 토큰**
이었다(`Maximum concurrency for 65,536 tokens per request: 5.72x`). 16384 는 그 대부분을 놀리고
있었다. 그리고 `--max-model-len` 자체는 **할당하지 않는다** — vLLM 은 풀을 `--gpu-memory-utilization`
으로 잡고, 풀이 이 길이의 시퀀스 하나도 못 담을 때만 기동을 거부한다.

이제 실질 상한은 장수 쪽(64)이고, 실측으로 이미지 20장 요청이 잘림 없이 통과한다.

`MAX_SIDE` 는 `judge_client.py` 의 상수이고 `JUDGE_IMAGE_SIDE` 로 덮어쓴다. 클라이언트가 보내기
전에 긴 변을 이 값으로 줄인다.

그래서 `JudgeClient` 는 **두 상한 중 작은 쪽**을 예산으로 잡고(서버의 `/v1/models` 에서 장수 상한과
`max_model_len` 을 읽는다), 넘치면 **실패할 요청을 보내는 대신 자산부터 버린다** — 후보는 절대
버리지 않는다. 자산 하나를 못 본
판단은 판단이지만 후보를 못 본 판단은 아니기 때문이다. 버린 개수는 `judge.json` 의
`assets_trimmed` 에 남고, 인벤토리에서 그만큼의 `asset=<image>` 마커도 같이 지워 슬롯이 어긋나지
않게 한다. 실제 예산은 시작할 때 `[judge] images per request: N` 으로 찍힌다 — 30 미만이면 큰
group 에서 자산이 잘린다는 경고도 같이 나온다. 늘리려면 `run_judge.sh --max-len 32768` 이거나
`JUDGE_IMAGE_SIDE=512` 다.

> **한때 이 자산 그림이 아예 안 들어갔다.** 슬롯은 열려 있는데 `choose()` 가 캔버스와 후보만 담아서,
> 그림이 자산 슬롯 개수만큼 밀렸다. 저장된 프롬프트 1,561개를 재생해 확인한 결과 **1,046개(67%)** 가
> 그 상태였고, 그중 150개는 후보가 그림을 **하나도** 못 받았으며, **1,046개 전부에서
> `[CANDIDATE k]` 가 `cand_k.png` 와 짝지어진 적이 없었다.** `judge_client` 가 슬롯 수와 이미지 수가
> 어긋나면 요청을 보내지 않고 `mode="slot_mismatch"` 로 돌려준다. **`qwen3_vl_pixel` 실행의 judge
> 결과는 이 상태에서 나온 것이라 baseline 으로 쓰면 안 된다.**

### 이미지 순서 (슬롯 순서와 일치해야 함)

| | turn 0 | turn k>0 |
|---|---|---|
| planner | 이미지 요소(index 오름차순) → 참조 5장 | 캔버스 1장 |
| predictor | 이미지 요소 전체 → 참조 5장 → 이번 group 의 이미지 자산 | 캔버스 1장 → 이번 group 의 이미지 자산 |

---

## 4. 데이터 소스

| 항목 | 경로 |
|---|---|
| 캔버스 / `render_image` / `render_text` | `POSTERGEN/DATA_GENERATION_PIPELINE/data/{train,test}_curated_final.json` |
| `title`, `intention` | `POSTERGEN/artifacts/viewer/design_metadata.json` (opencole 출처, test 2375/2375 커버) |
| Top-5 참조 | `POSTERGEN/data/{train,test}/reference_inf_{train,test}.json` |
| 요소 자산 | `/data/jaeho/layout/crello_images/<render_image[i]>` |
| 참조 이미지 | `/data2/jaeho/crello_images_revised/<ref_id>/layer_4.png` |

> `title` 은 crello 의 `title` 필드가 **아니다**. crello 는 `"Citation about green planet"` 인데
> planner 는 `"Go Green | We can help you"` 로 학습됐다. 반드시 `design_metadata.json` 을 쓴다.

---

## 5. 출력

```
<out-dir>/
  run_config.json      argv, 모델 경로, N, 온도, 프롬프트 sha256
  summary.jsonl        디자인당 1줄 (turns / assigned / fallbacks / seconds)
  <design_id>/
    meta.json          캔버스·요소·자산경로·참조·title·intention(+출처)
    turn_00/
      planner_prompt.txt   planner_images.json   planner_raw.txt   planner_plan.json
      predictor_prompt.txt predictor_images.json
      cand_0.txt  cand_1.txt  cand_2.txt        후보 원문
      cand_0.png  cand_1.png  cand_2.png        후보별 누적 렌더
      cand_meta.json       후보별 coverage / 버린 id / 보정 / 합성
      judge_prompt.txt     judge_raw.txt
      judge.json           chosen(=cand_*.png 인덱스) / pool / mode / coverage
      wrap_fix.json        --fix-wrap widen 일 때만: 넓힌 요소와 그 근거
      accepted.txt         이 turn 이 확정한 element JSON (위젠이 반영된 값)
      canvas.png           선택본 = 다음 turn 의 입력
    turn_01/ ...
    plans.md         turn 별 plan 을 한눈에 (layout_instruction·rationale 포함)
    prediction.txt   final.png   log.json
```

turn 별 렌더가 `cand_*.png` / `canvas.png` 로 남아 진행 과정을 그대로 볼 수 있고,
step 별 plan 은 `plans.md` 하나만 열면 된다.

`cand_*.txt` 는 **모델 원문**이다. 정제(`sanitize_prediction`)와 `--fix-wrap widen` 의 결과는
여기 반영되지 않는다 — 실제로 렌더되고 다음 turn 으로 넘어가는 값은 `accepted.txt` 에 있다.

> `--out-dir` 은 내부에서 절대경로로 바꾼다. canvas 경로가 HTTP 로 planner·judge 에 전달되는데
> 그 프로세스들은 cwd 가 달라서, 상대경로면 `FileNotFoundError` 가 나고 turn 1 부터 계속
> **강제 fallback** 으로 흘러간다(디자인은 "완성"되지만 planner 는 한 번도 안 돈다). 지금은
> 전송 전에 파일 존재를 확인해 즉시 실패시키고, fallback 이 걸리면 콘솔에 `[PLANNER FALLBACK]`
> 이 찍힌다.

---

## 6. 루프 세부

### judge 는 모든 후보를 본다 (coverage 게이트 없음)

**후보 N개가 전부 judge 에 들어가고, 라벨은 후보 인덱스 그대로다** — `[CANDIDATE 3]` 은 항상
`cand_3.png` 다. `choose(candidate_ids=[...])` 가 그 번호로 라벨을 붙이고 **그 번호를 그대로
돌려주므로**, 위치↔인덱스 변환이 코드 어디에도 없다.

예전에는 `coverage`(= plan 이 지시한 요소 중 실제로 내놓은 비율, `parsing.py:241`)가 최대인 후보만
넘기는 게이트가 있었다. 요소를 빠뜨린 후보가 더 "예뻐" 보여 이기는 걸 막으려는 것이었는데, 두 가지
이유로 없앴다.

1. judge 가 이제 **요소별 원본 자산 이미지**를 보므로 "빠진 게 있는가" 를 직접 확인할 수 있다.
   프롬프트에도 명시했다 — *"A candidate that dropped an element is not a valid winner however tidy
   it looks"*.
2. 걸러진 pool 을 넘기면 라벨이 **pool 위치**가 되어 `cand_*.png` 와 어긋났다(실측 1,561 turn 중
   2건). 안 거르면 이 문제가 구조적으로 사라진다.

`coverage` 는 막지 않고 `judge.json` 의 `coverage` 에 후보별로 **기록만** 한다 — judge 가 불완전한
후보를 선호하기 시작하면 눈에 보이도록.

N개가 전부 바이트 단위로 같으면 물어볼 게 없으므로 호출을 건너뛴다(`mode: identical_candidates`).
그건 게이트가 아니라 낭비 방지다.

### planner 출력 복구

마크다운 펜스 제거 → 첫 균형 `{...}` → `turn_plan` 없으면 벗겨진 객체 허용 → 이미 배정된/없는 id
제거 → 중복 제거 → 오름차순 → role 이 6종 밖이면 매핑 → `group_id` 중복이면 재발급 → 비면
**temperature 0.7 로 재요청**(기본이 greedy 라 그냥 재시도하면 같은 문자열) → 그래도 비면
**강제 그룹**(`elements=[min(remaining)]`). 강제 그룹이 있어 매 turn 최소 1개씩 줄고 루프가 끝난다.
무엇이 발동했는지는 `planner_plan.json` 의 `repairs` 에 남는다.

### predictor 출력 정제

`{...}` 추출 → 이번 group 의 index 만 유지 → 중복 제거 → geometry 정규화 → 텍스트 요소의 누락
속성을 crello GT 로 채움 → coverage 계산 → 아무도 배치 못 한 요소는 중앙에 합성 →
(`--fix-wrap widen` 이면) 폭이 좁아 wrap 이 망가뜨리는 요소를 넓힘.

이 체인의 결과가 `accepted.txt` 이고 렌더에 들어가는 값이다. `cand_*.txt` 는 손대지 않은 원문이다.

geometry 정규화가 필요한 이유: 모델이 가끔 `"height":"394"` 처럼 **`pos_N` 대신 따옴표 친 숫자**를
낸다. `unmap_pos_tokens` 는 `pos_N` 만 바꾸므로 그 값이 문자열째 skia 까지 가서 렌더가 통째로
실패한다(캔버스가 하얗게 나온다). 실측으로 잡은 케이스다.

텍스트 속성을 채우는 이유: `font`/`font_size`/`color` 등이 하나라도 없으면 렌더러의 스키마가 그
요소를 **조용히 버린다**. 부분적으로 맞은 예측이 통째로 사라지는 것을 막는다.

### 종료

`remaining` 소진 / `max_turns` 도달 / 2턴 연속 진전 없으면 `min(remaining)` 강제 배정.

---

## 7. 결과 뷰어

```bash
# 어느 env 든 된다 (renderer 와 wrap 헬퍼만 쓴다)
/home/cvlab19/anaconda3/envs/jaeho_qwen/bin/python \
    PIPELINE_NEW/serve_results.py --run <out-dir> --port 8610
```

- **목록**: 디자인별 **GT | 예측** 썸네일 쌍 + turn 수 / 배치 수 / fallback. `wrap 의심 많은 순` 으로
  정렬하면 깨진 샘플이 앞으로 온다.
- **디자인 페이지**: **GT · final · text bbox 오버레이** 3단, 텍스트 요소별 wrap 점검 표, 그리고 turn 마다
  **그 group 의 요소 썸네일**(이미지는 자산, 텍스트는 문자열) / plan(layout_instruction·rationale) /
  후보 N장 / judge 선택(초록 테두리) / 후보 원문.
- bbox 오버레이 색: 파랑 정상 · 빨강 wrap 의심 · 초록 GT 박스.
- GT 는 `/data2/jaeho/crello_images_revised/<id>/layer_4.png` — 모델이 학습한 바로 그 큐레이션
  주석으로 렌더한 것이다. `crello_images` 의 원본이 아니다.

### 썸네일과 캐시

원본 렌더는 장당 평균 450KB 라 367개 런의 목록 한 번이 **326MB** 였고, 캐시 헤더가 없어 디자인
페이지에 들어갔다 나올 때마다 전부 다시 받았다. 두 가지로 고쳤다.

- 모든 이미지 경로가 `?w=N` 을 받아 그 폭의 JPEG 을 준다. 목록은 320px, 후보는 460px, 요소는
  200px 를 쓴다. 큰 3단 패널(GT·final·bbox)만 원본 그대로다.
- 이미지 응답에 ETag + `Cache-Control: immutable` 을 단다. 런 결과물은 한번 쓰이면 안 바뀌고,
  아직 쓰이는 중이어도 ETag 가 mtime+size 를 담아 자동으로 무효화된다. HTML 은 `no-cache` + ETag
  라 항상 재검증하되 안 바뀌었으면 304 로 끝난다.

실측 (367 디자인, 목록의 이미지 734장):

| | 전송량 | |
|---|---|---|
| 이전 (원본, 캐시 없음) | 326.1 MB | |
| 첫 방문 (썸네일) | 12.6 MB | 26배 감소 |
| 뒤로 가기 (ETag) | 0.0 MB | 전부 304 |

썸네일은 `<out-dir>/.thumbs/` 에 캐시된다(367 디자인 기준 14MB, 753개). 소스의 mtime·size 가 키에
들어가므로 재실행하면 자동으로 새로 만든다. 지워도 되고, 런 디렉터리가 읽기 전용이면 메모리에만
올린다. 시작할 때 백그라운드 스레드가 목록용 썸네일을 미리 만든다.

`--no-thumbs` 로 끄면 예전처럼 원본 픽셀을 그대로 본다. `--no-prewarm` 은 미리 만들지 않고
요청받을 때 만든다.

### judge 프롬프트만 따로 실험하기

`JUDGE_DEBUG/` 는 끝난 실행에서 judge 가 판단해야 했던 turn 들을 그대로 꺼내와, planner·predictor
를 다시 돌리지 않고 프롬프트만 바꿔가며 재질의한다. 브라우저에서 프롬프트를 고치고 바로 결과를
보는 루프와, 프롬프트 두 개를 여러 케이스에 돌려 비교하는 CLI 가 있다. vLLM 과 OpenAI API 둘 다
붙는다. judge 가 후보를 고르는 데서 그치지 않고 **element 를 수정**하게 해보는 것도 된다(수정된
turn 만 다시 렌더해서 전/후를 나란히 보여준다). 자세한 건 `JUDGE_DEBUG/README.md`.

### predictor 샘플링 온도

`--predictor-temperature` 기본 1.0, `--predictor-top-p` 0.95. 온도를 올려 후보를 다양화하려 해도
효과가 거의 없다는 것을 실측했다(test 5개 디자인 × 앞 2턴, N=6, 단위는 pos bin 0~223):

| T | distinct/6 | 후보 간 산포 | GT 거리 평균 | GT 거리 best-of-6 | 불완전 출력 |
|---|---|---|---|---|---|
| 0.0 | 1.0 | — | — | — | 0% |
| 0.7 | 4.1 | 18.1 | 29.8 | 24.6 | 0% |
| 1.0 | 4.1 | 17.3 | 29.5 | 25.6 | 0% |
| 1.3 | 4.5 | 21.2 | 31.2 | 25.7 | 0% |
| 1.6 | 4.4 | 20.2 | 28.7 | 23.7 | 2% |

0.7~1.6 구간에서 다양성도 정확도도 사실상 평평하고, 차이는 이 표본 크기의 잡음 수준이다. 1.6 부터
불완전 출력이 생기므로 **1.0 을 유지하고 굳이 올린다면 1.2 정도까지**가 무난하다.

더 중요한 것은 이 표가 말해주는 다른 사실이다 — 후보들은 이미 서로 다르지만(T=1.0 에서 79% 가
전부 상이) **다 같이 틀린 쪽에 몰려 있다**. GT 거리 평균 ~29 bin(캔버스의 약 13%)이 best-of-6 에서도
~25 bin 밖에 안 줄어든다. 즉 병목은 다양성이 아니라 예측 정확도이고, 온도로는 해결되지 않는다.

### wrap 이 이상한 샘플을 찾는 법

텍스트 요소마다 **예측 폭으로 다시 wrap 해서 줄 수가 늘었는지**를 본다. 큐레이션 GT 는 wrap 이
원래 줄 구조를 그대로 재현하도록 만들어졌으므로, 줄 수가 늘었다는 것은 예측 폭이 GT 보다 좁다는
뜻이다. 표의 `pred/GT` 열이 그 비율을 바로 보여준다.

**run1(test 100개) 실측**: 텍스트 요소 439개 중 249개(56.7%)가 의심, 디자인 92/101 개가 하나 이상
포함. 예측 폭 / GT 폭은 중앙값 0.94 로 치우침은 없지만 **10분위 0.50 / 90분위 1.51 로 산포가 크다**
(44% 가 GT 보다 15% 이상 좁고, 31% 는 15% 이상 넓다).

즉 wrap 자체의 버그가 아니라 **예측 폭의 오차가 wrap 을 통해 줄 수 오차로 증폭되는** 구조다. wrap 이
없으면 폭이 틀려도 글자는 원래 줄에 남고 가로로만 넘치지만, wrap 에서는 줄이 늘어 세로로 밀리고
이웃 요소와 겹친다.

> 위 수치는 **GT 와 비교**한 진단이라 실행 후에만 쓸 수 있다. 추론 중에 같은 문제를 GT 없이
> 잡아내고 고치는 것이 `--fix-wrap widen` 이다(§2). 끝난 실행을 점검만 하려면
> `PIPELINE_NEW/wrap_check.py --run <out-dir>`.
>
> 위 56.7% 는 height 가 잉크를 못 덮던 시절의 `run1` 수치다. height 를 고친 데이터로 학습한
> 체크포인트에서는 12% 로 내려가고, `--fix-wrap widen` 을 켜면 0% 가 된다(test 12개 디자인 실측).

---

## 8. 검증

```bash
python PIPELINE_NEW/smoke.py --stage prompt      # GPU·서버 불필요
python PIPELINE_NEW/smoke.py --stage render      # env e2d
python PIPELINE_NEW/smoke.py --stage predictor   # env e2d + GPU
python PIPELINE_NEW/smoke.py --stage planner     # planner 서버 필요
python PIPELINE_NEW/smoke.py --stage judge       # judge 서버 필요
```

| 단계 | 확인하는 것 |
|---|---|
| `prompt` | 학습 샘플의 turn 을 재구성해 학습 json 과 **문자열·이미지 목록이 동일**한지. 자산 매핑과 element line 포맷을 한 번에 잡는다 |
| `render` | GT 예측 문자열 → 캔버스 크기의 비어있지 않은 PNG |
| `predictor` | vocab 128480, `pos_100` 이 단일 토큰, 후보가 `pos_N` 형태이고 서로 다름 |
| `planner` | `turn_plan` 파싱, role 6종, elements 비지 않음 |
| `judge` | 명백한 정답이 있는 합성 캔버스 3장에서 그것을 고름 |

실행 확인 결과(2026-08-11): 5단계 전부 통과. 전체 루프는 `5faaae28a637ee11e3f8dd9d`(6요소)에서
3 turn 만에 6/6 배치, fallback 0, 50초.

---

## 8.5 실제 입력 확인

`turn_NN/planner_prompt.txt` 는 **그 turn 의 새 user 메시지만** 저장한다. 모델이 실제로 받는 것은
지금까지의 대화 전체다. 재구성해서 파일로 뽑으려면:

```bash
PY=/home/cvlab19/anaconda3/envs/jaeho_qwen/bin/python
$PY PIPELINE_NEW/dump_conversation.py --who planner --run <run> --design <id> --out PIPELINE_NEW/examples
$PY PIPELINE_NEW/dump_conversation.py --who predictor --run <run> --design <id> --out ...
```

`--who` 로 나눈 이유는 두 토크나이저가 각자의 env 에서만 로드되기 때문이었다. planner 와 predictor
가 같은 env 로 합쳐진 지금은 llava 백엔드로 뽑을 때만 `e2d` 가 필요하다.
그리고 `examples/pipeline_deck.pdf` 는 이 파이프라인을 실제 실행 산출물로 따라가는 17쪽 발표
자료다 (`build_assets.py` → `build_deck.py` → `to_pdf.py` 로 다시 만들 수 있다).

`PIPELINE_NEW/examples/` 에 `5a13faffd8141396fe9968a2` 예시가 들어 있다 (4 turn).
planner 는 turn 마다 1561 → 4034 토큰, predictor 는 661 → 2216 토큰으로 누적된다.

---

## 9. 알아둘 것 (전부 실측으로 확인한 함정)

1. **요소 자산은 `render_image[index]` 다.** `ele_{index}.png` 가 아니다 — index 0 이 `ele_1.png`,
   index 5 가 `ele_13.png` 인 식이다(`ele_N` 은 crello 의 원래 z-order). 200/200 디자인에서
   `[render_image[i] for i in 이미지요소]` 가 학습 `image` 배열과 일치했다.
2. **이미지 요소 판별은 `render_text[i] == ""`.**
3. `pos_N ↔ px`: `px = round(N/223 * dim)`. left/width 는 폭, top/height 는 높이 기준.
4. `order` 의 의미는 **체크포인트마다 다르다** — 전역 z-rank(`--order-mode global`)이거나 group 내
   rank(`group`)이다. 어느 쪽이든 렌더 직전에 누적 문자열을 다시 정렬해야 하고, 모드를 잘못 고르면
   레이어만 틀린 그럴듯한 캔버스가 나온다. 위 「`--order-mode`」 참고.
5. **predictor N 샘플은 `generate(num_return_sequences=N)` 한 번**으로 얻는다. 두 백엔드 모두
   vision 인코딩과 prefill 이 1회로 끝난다. llava 는 이미지를 `inputs_embeds` 로 합친 뒤
   `super().generate` 를 부르므로 출력이 **새 토큰만** 나오고(프롬프트 접두를 자르면 안 된다),
   qwen 은 `input_ids` 로 생성하므로 `n_in` 만큼 잘라내야 한다.
6. **`use_cache=True` 를 명시한다.** 체크포인트 `config.json` 이 `use_cache: false` 라 그대로 두면
   KV 캐시 없이 O(n²) 로 디코딩된다(기존 `llava/infer/infer.py` 도 같은 문제를 갖고 있다).
6.5 **qwen predictor 는 `collapse_image_token_runs` 를 직접 불러야 한다.** 학습이
   `--visual_pooling 64` 였고, 그 설정은 merger 출력을 64토큰으로 줄이는 것과 `<|image_pad|>` 런을
   같은 길이로 줄이는 것 **두 가지**를 한다. forward 패치는 앞쪽만 하므로 추론에서 뒤쪽을 빠뜨리면
   `Image features and image tokens do not match` 로 죽는다. 이미지 크기(`min 16384`,
   `max 786432`, patch 16, `do_resize=False`)도 학습값과 같아야 한다.
7. **planner 는 `chat_template.jinja` 를 쓰지 않는다.** 학습 시 raw `<|im_start|>` 문자열을 직접
   만들었고 system 메시지가 없다. `apply_chat_template` 을 쓰면 system 블록이 끼어든다.
8. **`non_lora_state_dict.bin`(vision merger, 24 텐서) 을 반드시 싣는다.** `strict=False` 라 접두가
   어긋나면 아무것도 안 실리고 **랜덤 초기화 merger** 로 그럴듯한 쓰레기 plan 이 나온다.
   `planner_server.py` 가 `assert not unexpected` 로 기동 시 죽이고, 로드된 텐서 수를 찍는다.
9. **`OPENCOLE_WRAP_TEXT=1` 이 wrap-to-fit 켜짐이다**(0 이 끔). wrap 은 예측된 **폭**에 맞춰
   줄바꿈하므로 폭이 조금만 좁아도 없던 줄이 생긴다 — 끄는 대신 폭을 넓히는
   `--fix-wrap widen` 이 §2 에 있다. 파이프라인은 이 값과
   `OPENCOLE_EXTRA_FONTS=1` 을 `common/renderer_env.py` 에서 고정하므로 프로파일과 무관하게 항상
   학습과 같은 렌더가 된다. 참고로 `setup_env.sh` 의 `original` 프로파일은 원래 큐레이션 **이전**
   체크포인트 재현용이라 wrap 을 끄는 자리였다 — 지금은 주석과 값이 어긋나 있으니 그 프로파일로
   옛 체크포인트를 재현할 계획이면 정리가 필요하다.
10. **judge(vLLM)는 flashinfer 샘플러를 끈다.** 그게 켜져 있으면 시작할 때 CUDA 커널을 JIT 빌드하는데,
   `conda run` 이 env 의 gcc 14.3 을 PATH 앞에 놓고 CUDA 12.4 의 nvcc 는 gcc>13 을 거부한다.
   `NVCC_PREPEND_FLAGS` 로 `-ccbin` 을 줘도 flashinfer 가 뒤에 자기 것을 붙여 이긴다.
   `VLLM_USE_FLASHINFER_SAMPLER=0` 으로 컴파일 자체를 피한다(`servers/run_judge.sh`).
11. **judge 후보 이미지는 `[CANDIDATE k]` 라벨과 교차**해서 보내고, `k` 는 **후보 인덱스 그대로**
    다 — `cand_<k>.png` 및 `judge.json` 의 `chosen` 과 같은 번호라 변환이 없다. 라벨 없이 N장을
    붙이면 모델이 설명한 이미지와 다른 인덱스를 반환하는 일이 흔하다.
    예전에는 coverage 게이트가 거른 pool 을 넘겨서 라벨이 **pool 위치**였고(1,561 turn 중 2건에서
    `[CANDIDATE 1]` 이 `cand_1.png` 가 아니었다), 그 전에는 1 부터 세고 파서가 1 을 뺐다. 지금은
    모든 후보를 넘기므로 어긋날 수가 없다.
11.5 **judge 요청에는 요소별 자산 그림이 들어간다.** 인벤토리의 `asset=<image>` 는 진짜 슬롯이다 —
    한때 그림을 안 넣어줘서 **1,561 turn 중 1,046(67%)** 이 밀린 채로 판단됐다. §3 참고.
    vLLM 은 상한이 **둘**(장수 `--limit-mm-per-prompt`, 토큰 `--max-model-len`)이고 어느 쪽을 넘어도
    400 이라 판단 없이 후보 0 으로 폴백한다. 장수만 올려도 토큰에서 막히니 둘 다 봐야 한다.
12. FastAPI 라우트의 pydantic 모델은 **모듈 레벨**에 둔다. `from __future__ import annotations` 와
    함께 함수 안에 정의하면 FastAPI 가 타입을 못 찾아 body 를 query 파라미터로 취급하고, 모든
    POST 가 422 로 떨어진다.
13. `pkill -f` 는 자기 자신을 잡는다. 프로세스 정리는
    `ps -eo pid,args | awk '$2=="python" && /패턴/ {print $1}'` 로.
14. **`APPLY_OPACITY` 를 켜면 예측 렌더가 백지가 됐었다.** 렌더러가 `example["opacity"]` 를
    읽는데 예측에는 그 필드가 없어서 `render()` 전체가 `KeyError('opacity')` 로 죽고, 파이프라인은
    "6/6 배정, fallback 0" 이라 **성공을 보고하면서 순백 이미지를 냈다**. 지금은 플래그가 꺼져 있고
    `convert_for_renderer` 도 1.0 을 채우므로 켜도 죽지는 않지만, 예측에는 적용할 opacity 가 없어
    효과도 없다. 캔버스가 비어 보이면 이 계열을 먼저 의심한다.
15. **`conda run` 으로 orchestrator 를 부르지 않는다.** `--n` 을 자기 `--name` 의 약자로 읽는다.
    env 의 python 을 직접 부른다.
16. **`jaeho_qwen` 에 이 저장소 패키지는 editable 로, `--no-deps` 로 설치한다.** 그냥 설치하면
    의존성이 transformers 를 4.x 로 되돌린다. `.pth` 로 경로만 추가하는 것도 안 된다 —
    `run_pipeline.py` 가 `sys.path.insert(0, PIPELINE_NEW)` 를 하는데 `PIPELINE_NEW/common` 과
    `dataset/src/common` 이 둘 다 정규 패키지라 앞선 쪽이 이겨 `common.io` 를 못 찾는다.
    editable 설치는 MetaPathFinder 를 등록해 경로 순서와 무관하게 잡는다.
17. **`/mnt/ssd1` 은 재부팅 후 `/mnt/sda1` 이 됐다.** planner 체크포인트가 거기 있다.
    `build_predict_agent_test.py` 에 옛 경로 참조가 아직 남아 있다.

### 품질에 관한 참고

- 그 `note.txt` 는 **llava 백엔드의 옛 체크포인트** 것이다 (`"multi turn 제대로 반영 안됨"`).
  현재 기본값은 qwen `PIPELINE_NEW_PIXEL_SORTED_H/checkpoint-1420` 이고 별개다. 그래도 turn 1 이후
  품질이 기대에 못 미치면 파이프라인보다 체크포인트를 먼저 의심하는 편이 낫다.
- planner 는 학습 시 **GT 레이아웃으로 렌더한 캔버스**를 봤지만 추론 시에는 predictor 출력 캔버스를
  본다. 초반 turn 이 무너지면 그 뒤가 같이 무너질 수 있다. `log.json` 의 turn 별 role·group 크기를
  보면 열화가 보인다.
- turn 0 의 배경 배치는 디자인에 따라 편차가 크다. 실측(train 5개, greedy): 3개는 GT 와 정확히
  일치(`[0,0,223,223]`), 1개는 근접, 1개는 크게 빗나갔다.

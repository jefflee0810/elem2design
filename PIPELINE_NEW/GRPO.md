# GRPO 학습이 어떻게 도는가, 그리고 멀티턴 predictor 에 턴별 보상을 줄 수 있는가

`Qwen-VL-Series-Finetune/scripts/finetune_grpo.sh` 와 그 아래 코드
(`src/train/train_grpo.py`, `src/dataset/grpo_dataset.py`, `src/trainer/grpo_trainer.py`, TRL 0.25.0)
를 읽고 정리한 것이다.

**결론부터**: 지금 코드로는 **멀티턴 학습 자체가 안 된다.** 데이터셋이 대화의 첫 turn 만 잘라 쓰고,
보상은 turn 이 아니라 "프롬프트 하나에 대한 completion 하나"에 붙는다. 턴별 보상을 주려면
데이터를 어떻게 만드느냐의 문제이지 GRPO 를 고치는 문제가 아니다 — 아래 3가지 방법이 있고
난이도가 크게 다르다.

---

## 1. GRPO 한 스텝이 하는 일

SFT 는 정답 문자열 하나를 주고 그걸 따라 하게 한다. GRPO 는 정답을 주지 않는다. **같은 프롬프트에
여러 답을 만들게 하고, 그 답들끼리 비교해서 평균보다 나은 답 쪽으로 민다.** 비교 대상이 그룹 안에
있으므로 value network 가 없어도 된다는 것이 GRPO(Group Relative Policy Optimization)의 요지다.

한 스텝은 다음 순서로 돈다.

### (1) 프롬프트 준비 — `grpo_dataset.py`

`GRPODataset.__getitem__` 은 SFT 데이터셋과 달리 **대화를 조립하지 않는다**:

```python
user_input  = conversations[0]
gpt_response = conversations[1]
...
user_prompt = system_message + f"<|im_start|>user\n{user_input['content']}<|im_end|>\n" \
                             + f"<|im_start|>assistant\n{assistant_prefill}"
return dict(prompt=user_prompt, assistant=assistant_prompt)
```

- `prompt` 는 **assistant 헤더까지만** 열어둔 문자열이다. 모델이 그 뒤를 채운다.
- `assistant` 는 GT 답변인데, **학습 신호로 쓰이지 않는다.** reward 함수가 참조용으로 받을 뿐이다
  (`accuracy_reward(completions, assistant, ...)`).
- **`conversations[2]` 이후는 버려진다.** 이것이 멀티턴 이야기의 출발점이다.

### (2) 생성 — 프롬프트당 `--num_generations` 개

`_generate_single_turn` 이 프롬프트를 `num_generations` 번 복제해 샘플링한다. 함수 이름 그대로
**single turn** 이다. 이미지는 `_current_images` 로 넘겨 `processor(..., do_resize=False)` 에 붙는다.

스크립트의 `--num_generations 2` 는 그룹 크기다. 그룹 안에서 서로 비교하는 구조이므로 2 는 최소값이고
(둘 중 하나는 평균보다 위, 하나는 아래) 보통 4~8 을 쓴다.

### (3) 보상 — `reward_funcs`

`load_reward_funcs("train.reward_funcs")` 가 그 모듈에서 **이름이 `_reward` 로 끝나는 함수를 전부
자동 수집**한다. 정의된 줄 번호 순서를 유지한다. 현재 두 개가 있다:

| 함수 | 하는 일 |
|---|---|
| `accuracy_reward` | `completion` 과 GT `assistant` 를 비교. math_verify 가 있으면 수식 검증, 없으면 소문자 정확 일치 |
| `format_reward` | `<think>...</think><answer>...</answer>` 형태인지 정규식 검사 |

호출 규약은 이렇다:

```python
def my_reward(completions, **kwargs) -> list[float]
```

`completions` 는 `B*G` 개의 문자열이고, `kwargs` 로 데이터셋 항목의 나머지 컬럼이 전부 들어온다
(`prompt`/`completion`/`completion_ids` 제외). 즉 데이터셋 dict 에 `design_id` 를 넣어두면 reward
함수에서 `design_id` 로 받는다 — **레이아웃 보상을 만들 때 이 경로로 GT 를 끌어온다.**

여러 함수의 값은 `reward_weights` 로 가중합된다.

### (4) 어드밴티지 — 그룹 안에서 평균을 뺀다

```python
mean_grouped = rewards.view(-1, num_generations).mean(dim=1).repeat_interleave(num_generations)
advantages   = rewards - mean_grouped          # scale_rewards 에 따라 std 로 나눔
```

여기가 GRPO 의 핵심이자, 아래 멀티턴 논의의 제약이 나오는 곳이다. **어드밴티지는
`(B*G,)` 짜리 스칼라 벡터**다 — 답변 하나에 숫자 하나.

같은 그룹의 답이 전부 같은 점수를 받으면 어드밴티지가 0 이 되어 그 그룹은 학습에 기여하지 않는다.
**보상이 후보를 갈라야 신호가 생긴다.**

### (5) 손실 — 토큰마다 같은 어드밴티지

```python
coef_1 = exp(logp - logp_old)                   # importance ratio
per_token_loss = -min(coef_1 * A, clip(coef_1) * A)
```

`advantages.unsqueeze(1)` 로 브로드캐스트하므로 **completion 의 모든 토큰이 같은 어드밴티지를
받는다.** 토큰별로 다른 신용 배분은 없다.

`--use_liger_loss True` 면 Liger 커널 구현을 쓰고 `--liger_grpo_loss_type` 으로 정규화 방식을 고른다
(`grpo` / `bnpo` / `dr_grpo` / `dapo`(기본) / `cispo` / `sapo` / `luspo`). `dr_grpo` 는
`--max_completion_length` 가 필요하다.

`beta != 0` 이면 참조 모델과의 KL 을 더한다. LoRA 를 쓰면 참조 모델을 따로 올리지 않고
`disable_adapter()` 로 베이스를 참조로 삼는다 — 메모리가 절반이다.

### (6) 스크립트 설정에서 눈여겨볼 것

```bash
--deepspeed scripts/zero3.json      # SFT 는 zero2. 생성 중 파라미터를 모아야 해서 zero3
--freeze_vision_tower False         # SFT 스크립트와 반대로 ViT 를 연다
--freeze_llm True --freeze_merger False
--num_generations 2                 # 그룹 크기
--max_prompt_length 512             # 프롬프트가 이보다 길면 잘린다 (아래 주의)
--max_completion_length 256
--learning_rate 5e-6                # SFT 의 1e-4 보다 20배 작다
--image_max_pixels $((256 * 28 * 28))
```

우리 predictor 에 그대로 쓰면 **`--max_prompt_length 512` 에서 사고가 난다.** 실측한 첫 turn
프롬프트가 2,416자(≈660토큰)이고 여기에 이미지가 20장 붙으면 pooling 후에도 수천 토큰이다.

잘리는 방향이 특히 나쁘다. `_generate_single_turn` 은 프로세서에 `padding_side="left"` 와
`truncation=True` 를 함께 넘기는데, **truncation 방향은 padding 과 별개**이고 Qwen 토크나이저의
`truncation_side` 는 `right` 다(실측 확인). 즉 **프롬프트의 뒷부분이 잘린다** — 정작 필요한
`$target_group_elements` 와 `<|im_start|>assistant` 헤더가 날아간다.

게다가 잘린 자리에 `<|image_pad|>` 가 걸리면 이미지 특징 개수와 토큰 개수가 어긋나
`ValueError: Image features and image tokens do not match` 로 죽는다. 조용히 잘못 학습되기 전에
터진다는 점은 다행이지만, 어쨌든 **실제 프롬프트 길이를 재서 그보다 크게 잡아야 한다.**

`28*28` 은 Qwen2.5-VL 기준이라 Qwen3-VL 은 `32*32` 로 바꿔야 한다.

---

## 2. 멀티턴 predictor 에 턴별 보상을 줄 수 있는가

### 지금 코드로는 안 된다

두 군데가 막는다.

1. **데이터셋이 첫 turn 만 쓴다.** `conversations[0]`, `[1]` 만 읽는다. 우리 predictor 데이터는
   디자인당 turn 이 4~10 개인데 나머지가 통째로 버려진다.
2. **보상 단위가 "프롬프트 1개 : completion 1개"** 다. `rewards` 는 `(B*G,)`, 어드밴티지도
   `(B*G,)`, 손실은 그 스칼라를 completion 토큰 전체에 뿌린다. "turn 3 은 잘했고 turn 5 는
   못했다" 를 표현할 자리가 구조적으로 없다.

TRL 0.25.0 에 `rollout_func` 훅이 있어서 생성 루프를 직접 짤 수는 있다(실험적 기능). 하지만 그것도
**하나의 completion 에 하나의 스칼라 보상**이라는 계약은 바꾸지 않는다.

### 방법 세 가지

#### A. turn 을 독립 샘플로 펼친다 — 사실상 턴별 보상 (권장)

멀티턴 대화 하나를 turn 개수만큼의 GRPO 샘플로 쪼갠다. 각 샘플의 프롬프트는 **그 turn 까지의 누적
대화**이고, completion 은 그 turn 의 답이다.

```
design D, turn t  ->  prompt = <turn 0..t-1 전체> + <turn t 의 user>
                      completion = turn t 의 element JSON
                      reward = 그 group 의 배치 품질
```

- 데이터 준비만 하면 되고 **GRPO 코드는 안 고쳐도 된다.** 다만 `GRPODataset` 이 첫 turn 만 읽으므로,
  펼친 결과를 "user 1개 + gpt 1개" 짜리 대화로 저장하면 그대로 먹는다.
- 그룹 정규화가 **같은 (디자인, turn) 안에서** 일어난다. 같은 상황에서 나온 후보끼리 비교하는 것이라
  비교가 공정하다.
- 한계: 이전 turn 은 **GT 로 고정**된다(teacher forcing). 실제 추론에서는 자기가 만든 캔버스 위에
  쌓는데, 학습에서는 항상 정답 캔버스 위에서 배운다. 초반 turn 의 실수가 뒤 turn 에 미치는 영향을
  배우지 못한다.
- 캔버스 이미지도 미리 렌더해 두어야 한다. 우리는 이미 있다 —
  `DATA_GENERATION_PIPELINE/.../cumulative_renders/`.

#### B. 디자인 전체를 한 번에 굴리고 최종 보상만 준다

한 completion 이 디자인 전체(모든 turn 의 출력)가 되게 하고, 완성된 포스터 하나에 점수를 준다.

- **턴별 보상이 아니다.** 잘된 turn 과 망친 turn 이 같은 어드밴티지를 받는다(손실이 토큰마다 같은
  값을 쓰므로). 신용 배분이 뭉개진다.
- completion 길이가 폭발한다. 요소 24개면 수천 토큰이고 `--max_completion_length` 를 그만큼 키워야
  한다.
- 중간 캔버스를 렌더해서 다시 넣는 인터리브 구조를 GRPO 생성 루프에 넣어야 하므로 `rollout_func`
  구현이 필요하다.

#### C. `rollout_func` 로 진짜 멀티턴 롤아웃을 짠다

TRL 의 실험적 훅으로 "생성 → 렌더 → 다음 turn 프롬프트 구성 → 생성" 을 직접 돌린다. 우리 파이프라인
(`run_pipeline.py`)이 이미 하는 일이라 로직 자체는 있다.

- **자기가 만든 캔버스 위에서 배우므로** A 의 한계가 사라진다. 학습과 추론의 분포가 일치한다.
- 대신 turn 별 보상을 어드밴티지로 흘리려면 **손실 쪽을 고쳐야 한다.** 지금은
  `advantages.unsqueeze(1)` 로 모든 토큰에 같은 값을 뿌리는데, turn 마다 다른 값을 주려면 completion
  구간별 어드밴티지 텐서를 만들어 마스크로 곱해야 한다. TRL 이 지원하지 않는 부분이다.
- 롤아웃마다 skia 렌더가 turn 수 × `num_generations` 번 돈다. 학습 루프 안에서 CPU 렌더가 도는 것이라
  처리량을 먼저 재봐야 한다.

### 권고

**A 로 시작한다.** 데이터 생성만으로 "각 turn 이 자기 배치에 대해 보상을 받는" 형태가 되고, 코드
변경이 없어 무엇이 효과가 있었는지 판별하기 쉽다. A 로 보상 함수를 다듬은 뒤에도 학습·추론 분포
차이가 문제로 드러나면 그때 C 로 간다.

---

## 3. 레이아웃 보상은 무엇으로 줄 것인가

`accuracy_reward` 의 문자열 일치는 좌표에는 무의미하다. `train/reward_funcs.py` 에 `_reward` 로
끝나는 함수를 추가하면 자동으로 수집된다. 우리 도메인에서 바로 쓸 수 있는 재료:

| 보상 | 근거 | 이미 있는 것 |
|---|---|---|
| 박스 IoU | 예측 박스 vs GT 박스 | `*_curated_final.json` |
| 줄 수 일치 | GT 폭에서 렌더한 줄 수와 같은가 | `auto_line.wrap_to_box` |
| font_size 비율 | GT 대비 ±10% 이내인가 | GT 속성 |
| 캔버스 이탈 | 요소가 밖으로 나갔는가 | 계산만 하면 됨 |
| 겹침 | 텍스트끼리 잉크가 겹치는가 | `classify_overlaps` 계열 |
| 형식 유효성 | 파싱되는가, 그룹의 요소를 다 냈는가 | `parsing.sanitize_prediction` 의 `coverage` |

주의할 점 두 가지.

**보상이 후보를 갈라야 한다.** 그룹 안 후보들이 같은 점수를 받으면 어드밴티지가 0 이고 그 스텝은
버려진다. 실제로 우리 파이프라인의 turn 0(배경 1개)은 세 후보가 **바이트 단위로 동일**하게 나온 적이
있다. 그런 turn 은 GRPO 신호가 없다.

**형식 보상을 먼저 건다.** 파싱 실패한 출력에 0 을 주는 함수가 없으면, 모델이 보상을 피해 형식을
망가뜨리는 방향으로 갈 수 있다. `sanitize_prediction` 의 `coverage` 를 그대로 쓰면 된다.

---

## 4. 실행 전 점검표

- [ ] `--max_prompt_length` 를 실제 프롬프트 길이로 잰 뒤 설정한다 (기본 512 는 확실히 부족하고,
      잘리는 쪽이 프롬프트 **뒤**라 target group 이 날아간다)
- [ ] `image_min/max_pixels` 를 `28*28` → `32*32` 로 (Qwen3-VL)
- [ ] SFT 와 같은 `--visual_pooling 64` 를 쓸 것인지 결정하고, 쓴다면 GRPO 경로에도 붙는지 확인
      (SFT 데이터셋에만 `collapse_image_token_runs` 가 있다)
- [ ] `--num_generations` 를 2 보다 크게 (4~8)
- [ ] 형식 보상을 최소 하나 포함
- [ ] `reward_funcs.py` 는 이름이 `_reward` 로 끝나는 함수를 **전부** 자동 수집한다 — 실험용 함수를
      두면 그것도 학습에 들어간다

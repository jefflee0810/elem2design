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
- `conversations[2]` **이후는 버려진다.** 이것이 멀티턴 이야기의 출발점이다.



### (2) 생성 — 프롬프트당 `--num_generations` 개

복제는 **데이터로더가** 한다(`RepeatSampler(mini_repeat_count=num_generations)`). `_generate_single_turn`
은 이미 G 번 복제되어 들어온 프롬프트 리스트를 그대로 `generate` 에 넘길 뿐이고, 함수 이름 그대로
**single turn** 이다. 이미지는 `_current_images` 로 넘겨 `processor(..., do_resize=False)` 에 붙는다.
GPU 에 어떻게 얹히는지는 §2 에서 따로 본다.

스크립트의 `--num_generations 2` 는 그룹 크기다. 그룹 안에서 서로 비교하는 구조이므로 2 는 최소값이고
(둘 중 하나는 평균보다 위, 하나는 아래) 보통 4~8 을 쓴다.

### (3) 보상 — `reward_funcs`

`load_reward_funcs("train.reward_funcs")` 가 그 모듈에서 **이름이** `_reward` **로 끝나는 함수를 전부
자동 수집**한다. 정의된 줄 번호 순서를 유지한다. 현재 두 개가 있다:


| 함수                | 하는 일                                                                       |
| ----------------- | -------------------------------------------------------------------------- |
| `accuracy_reward` | `completion` 과 GT `assistant` 를 비교. math_verify 가 있으면 수식 검증, 없으면 소문자 정확 일치 |
| `format_reward`   | `<think>...</think><answer>...</answer>` 형태인지 정규식 검사                       |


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

여기가 GRPO 의 핵심이자, 아래 멀티턴 논의의 제약이 나오는 곳이다. **어드밴티지는**
`(B*G,)` **짜리 스칼라 벡터**다 — 답변 하나에 숫자 하나.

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

우리 predictor 에 그대로 쓰면 `--max_prompt_length 512` **에서 사고가 난다.** 실측한 첫 turn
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

## 2. 샘플이 GPU 에 어떻게 올라가는가

SFT 는 단순하다 — GPU 하나가 `per_device_train_batch_size` 개를 forward 한다. GRPO 는 **단계마다
배치 크기가 다르다.** 그리고 "그룹"은 GPU 입장에서 특별한 단위가 **아니다**.

### 먼저: `generate()` 와 학습 forward 는 다른 것이다

GRPO 한 스텝에는 모델을 통과시키는 일이 **두 번** 나온다. 이름이 둘 다 "forward" 라 헷갈리는데
목적도 비용도 전혀 다르다.

**SFT 에는 학습 forward 밖에 없다.** 정답이 데이터에 들어있으니 바로 그걸로 loss 를 만든다.
GRPO 는 정답이 없어서 **모델이 답을 먼저 만들어야** 하고, 그게 `generate()` 다.

|  | `generate()` (롤아웃) | 학습 forward |
|---|---|---|
| 하는 일 | 답을 **만든다** (샘플링) | 만들어진 답의 **logp 를 구한다** |
| 입력 | 프롬프트만 | 프롬프트 + completion (이미 다 안다) |
| 출력 | 새 토큰들 | 토큰별 log 확률 |
| gradient | **없음** (`torch.no_grad()`) | **있음** → backward |
| 모델 통과 횟수 | completion 길이만큼 **순차** (256토큰이면 256번) | **딱 1번** (전 토큰 병렬) |
| KV 캐시 | **필요** — 그래서 메모리를 먹는다 | `use_cache=False` (`grpo_trainer.py:703`) |
| 최적화 | — | `logits_to_keep` 으로 completion 구간 logits 만 계산 |

핵심은 **autoregressive 냐 아니냐**다. `generate()` 는 다음 토큰을 알 수 없으니 한 개씩 뽑아가며
256번 순차로 돈다(그래서 느리고, 그동안 KV 캐시를 들고 있어야 한다). 학습 forward 는 completion 이
**이미 확정**되어 있으므로 전체 시퀀스를 한 번에 넣고 각 위치의 logp 를 병렬로 뽑는다 — SFT 의
teacher forcing 과 똑같다.

그래서 한 optimizer step 은 이렇게 흐른다:

```
1. generate()      프롬프트 → 후보 completion G 개씩          (no_grad, 순차 256스텝, KV 캐시)
2. 보상 계산        completion 문자열 → 점수 → 어드밴티지        (CPU, reward 함수)
3. 학습 forward     프롬프트+completion → logp → loss → backward (grad, 1회, GA 번 반복)
```

1번은 optimizer step 당 한 번, 3번은 GA 번이다. 앞 절의 "GPU 당 16행 vs 2행" 차이가 여기서 나온다 —
1번은 8번의 micro-step 이 쓸 데이터를 통째로 만들고, 3번은 그걸 2행씩 나눠 먹는다.

### 변수들의 의미

먼저 **GRPO 에서 "행(row)" 은 (프롬프트, 생성) 쌍**이라는 점을 잡고 가야 한다. SFT 에서 배치 크기가
"샘플 몇 개"였다면, GRPO 에서는 "**고유 프롬프트 × G**" 다. 이걸 헷갈리면 아래 식이 전부 이상해진다.

| 변수 | 의미 | 세는 단위 |
|---|---|---|
| `per_device_train_batch_size` (BPD) | 학습 micro-step 하나에서 **GPU 하나가** 처리하는 행 수 | 행 |
| `num_processes` | 프로세스(=GPU) 개수. `world_size` | — |
| `gradient_accumulation_steps` (GA) | optimizer step 하나를 만드는 micro-step 수 | — |
| `num_generations` (**G**) | 프롬프트 하나당 만들 후보 수 = **그룹 크기** | — |
| `steps_per_generation` | 생성 **1회**가 몇 개의 micro-step 을 먹여살리는가 | — |
| `generation_batch_size` | 생성 1회에서 만드는 **전역** 행 수 | 행 |
| `num_iterations` (μ) | 같은 생성 배치로 optimizer step 을 몇 번 밟는가 (기본 1) | — |

`steps_per_generation` 과 `num_iterations` 이 헷갈리기 쉬운데 방향이 다르다.
`steps_per_generation` 은 **한 optimizer step 안에서** 생성을 몇 개의 micro-step 에 나눠 쓰는지이고,
`num_iterations` 은 **같은 데이터로 optimizer step 자체를 몇 번** 반복하는지(PPO 의 epoch)다.

### 세 값이 서로를 정하는 방식

**우리 스크립트는 둘 다 주지 않으므로 첫 줄(기본 분기)만 해당된다.** `generation_batch_size` 와
`steps_per_generation` 은 같은 하나를 다르게 표현한 것이라 주더라도 둘 중 하나만 준다. 어느 분기로
가든 결론은 하나다 (`grpo_config.py:678-696`):

```python
generation_batch_size == per_device_train_batch_size × num_processes × steps_per_generation
```

| 준 값 | TRL 이 하는 일 |
|---|---|
| 둘 다 안 줌 (기본) | `steps_per_generation = gradient_accumulation_steps` 로 두고 위 식으로 `generation_batch_size` 계산 |
| `generation_batch_size` 만 | 전역 배치(`BPD × num_processes`)로 나눠 `steps_per_generation` 을 **역산**. 안 나눠떨어지면 에러 |
| `steps_per_generation` 만 | 위 식으로 `generation_batch_size` 계산 |
| 둘 다 | **에러** — "can not be both configured at the same time" |

기본값(`steps_per_generation = GA`)이 뜻하는 바가 중요하다: 이때
`generation_batch_size = BPD × num_processes × GA` 는 정확히 **한 optimizer step 이 소비하는 전역
행 수**와 같다. 즉 **optimizer step 마다 정확히 한 번 생성한다.**

### `steps_per_generation` — 안 건드려도 된다

먼저: **`finetune_grpo.sh` 는 이 값을 주지 않는다.** `--steps_per_generation` 도
`--generation_batch_size` 도 스크립트·`params.py`·`train_grpo.py` 어디에도 없다. 즉 항상 기본 분기로
가서 `steps_per_generation = gradient_accumulation_steps` 가 되고, **`BPD` 와 `GA` 만 정하면 나머지는
자동으로 정해진다.** 아래는 "왜 이런 값이 존재하는가"이지 설정해야 할 항목이 아니다.

**한 줄 요약: `generate()` 를 몇 번에 나눠 부를지다.** optimizer step 하나가 소비할 행 수는 이미
`BPD × n_gpu × GA` 로 정해져 있고, 그 행들을 *한 번에* 만들지 *여러 번에 나눠* 만들지를 정하는 값이다.

`BPD=2, n_gpu=4, GA=8` 로 그려본다. 헷갈리기 쉬우니 **아래 그림의 숫자는 전부 전역(4 GPU 합계)**
이고, GPU 당 값은 그 옆에 따로 적는다.

```
기본값 steps_per_generation = GA = 8   ← 스크립트가 쓰는 것

micro-step    0    1    2    3    4    5    6    7  → optimizer.step()
generate()  [ ============ 64행 한 번에 ============ ]      GPU 당 16행  ← 메모리 피크
                     ↓ 버퍼에서 2행씩 꺼내 쓴다 ↓
학습 forward  8    8    8    8    8    8    8    8          GPU 당  2행
              └──────────── 합계 64행 ────────────┘
```

```
steps_per_generation = 2 로 낮추면

micro-step    0    1    2    3    4    5    6    7  → optimizer.step()
generate()  [ 16행 ]  [ 16행 ]  [ 16행 ]  [ 16행 ]          GPU 당  4행  ← 피크가 1/4
학습 forward  8    8    8    8    8    8    8    8          GPU 당  2행
              └──────────── 합계 64행 ────────────┘
```

단위를 한 표로 못박으면:

| | 전역 | GPU 당 |
|---|---|---|
| micro-step 1회 (학습 forward) | `BPD × n_gpu` = 8행 | `BPD` = 2행 |
| optimizer step 1회 (= micro-step × GA) | `BPD × n_gpu × GA` = **64행** | 16행 |
| `generate()` 1회 (기본 설정) | `generation_batch_size` = **64행** | `BPD × steps_per_generation` = 16행 |

**생성은 micro-step 마다가 아니라 optimizer step 한 번치를 통째로 미리 만든다.** 그래서 학습
forward 는 GPU 당 2행인데 생성은 GPU 당 16행이고, 메모리 피크가 생성 쪽에 생긴다.

`steps_per_generation` 을 "생성 쪽 BPD" 로 읽고 싶어지는데, 정확히는 **배치 크기가 아니라 배수**다:
GPU 당 생성 배치는 `BPD × steps_per_generation` 이고, `steps_per_generation` 은 그 중 배수 쪽이다.
역할을 갈라 보면:

| 노브 | 학습 forward 배치 | 생성 배치 | 전역 배치 |
|---|---|---|---|
| `BPD` | **바뀜** | 바뀜 | **바뀜** |
| `steps_per_generation` | 그대로 | **바뀜** | 그대로 |
| `GA` | 그대로 | 바뀜 (기본값에 묶여서) | **바뀜** |

**생성 배치만 따로 건드릴 수 있는 유일한 노브**라는 뜻이다. 다만 `BPD` 같은 순수 배치 파라미터와
달리 배치 크기와 **생성 빈도**를 동시에 정한다 — 같은 값의 앞뒷면이라 배치를 1/4 로 줄이면 자동으로
4배 자주 부르게 된다.

**두 경우 모두 optimizer step 당 64행으로 똑같다.** 총량도 학습 결과도 같고, `generate()` 호출을
잘게 쪼갰을 뿐이다. 그래서 이 값은 사실상 **생성 단계의 메모리 피크 조절기**다 — §3 의 KV 캐시가
곧바로 그만큼 줄어든다. 대신 호출 횟수가 늘어 조금 느려진다.

중요한 건 이렇게 쪼개도 **on-policy 가 유지된다**는 점이다. `optimizer.step()` 전까지는 가중치가
안 바뀌므로, 같은 optimizer step 안에서 네 번 생성하든 한 번 생성하든 정책이 동일하다.

반대 방향(`> GA`)이나 `num_iterations > 1` 은 이야기가 다르다. 생성 1회가 여러 optimizer step 에
걸치면 뒤쪽 step 은 **이미 갱신된 정책으로 옛 데이터**를 학습하게 되어 off-policy 가 되고,
importance sampling 보정이 필요해진다. TRL 이 그 조건을 이렇게 잡는다:

```python
# grpo_trainer.py:442 — 정렬되어 있으면 old == current 라 계산을 건너뛴다
if gradient_accumulation_steps % (steps_per_generation * num_iterations) != 0:
    old_per_token_logps = <추가 forward 1회>       # 메모리·시간 추가
else:
    old_per_token_logps = None
```

조건이 `<=` 가 아니라 **나눠떨어짐**이다. `GA=8` 이면 `steps_per_generation` 이 1·2·4·8 일 때
공짜고, 3·5·16 이면 forward 가 한 번 더 붙는다. **메모리를 아끼려고 줄일 때는 GA 의 약수로 잡을 것.**

정리하면 세 경우:

| | 생성 횟수 | 정책 | 언제 쓰나 |
|---|---|---|---|
| `= GA` (기본, 스크립트) | optimizer step 당 1번 | on-policy | 그냥 두면 이것 |
| `< GA` (GA 의 약수) | optimizer step 당 여러 번 | on-policy | **생성에서 OOM 날 때** |
| `> GA` | 여러 optimizer step 이 공유 | off-policy | 생성이 비싸 재사용하고 싶을 때 |

한 가지 더: 생성 직후 `shuffle_sequence_dict` 이 배치를 섞는다. 어드밴티지는 **섞기 전에 이미
계산**되므로(`_generate_and_score_completions` 안에서), 그룹 멤버가 micro-batch 나 GPU 로 흩어져도
문제가 없다. 오히려 같은 그룹이 한 micro-batch 에 몰려 gradient 가 상관되는 것을 막아준다.

### 나눠떨어져야 하는 조건들

```python
if generation_batch_size % num_generations != 0:   # grpo_config.py:708
    raise ValueError(...)
if num_generations < 2:                            # :714
    raise ValueError(...)
```

**왜 나눠떨어져야 하나.** 어드밴티지가 `rewards.view(-1, num_generations)` 로 계산된다. 생성 배치에
그룹이 **정수 개**로 딱 들어가지 않으면 이 reshape 자체가 불가능하고, 억지로 맞추면 어떤 그룹은
후보 일부만으로 평균·표준편차를 내게 된다 — 비교 기준이 그룹마다 달라져 어드밴티지가 망가진다.
그래서 "부분 그룹 금지"를 config 단계에서 막는다.

`num_generations >= 2` 인 이유도 같다. 후보가 1개면 그룹 평균이 자기 자신이라 어드밴티지가 항상 0 이
되어 학습 신호가 아예 없다.

eval 을 켜면 조건이 하나 더 붙는다 (`:700`):
`per_device_eval_batch_size × num_processes` 도 `num_generations` 로 나눠떨어져야 한다.

### 데이터로더가 복제한다 — `RepeatSampler`

```python
# _get_train_sampler (grpo_trainer.py:751)
RepeatSampler(
    mini_repeat_count = num_generations,                        # 같은 프롬프트를 연속 G 번
    batch_size        = generation_batch_size // num_generations,  # 한 배치의 "고유 프롬프트" 수
    repeat_count      = num_iterations * steps_per_generation,     # 같은 묶음을 몇 번 더 흘릴지
)
```

세 파라미터가 각각 다른 축을 담당한다 (TRL docstring 의 그림, `mini_repeat_count=3`):

```
mini_repeat_count = 3
      -   -   -
     [0,  0,  0,  1,  1,  1,  2,  2,  2,  3,  3,  3,      |
      4,  4,  4,  5,  5,  5,  6,  6,  6,  7,  7,  7,      |  repeat_count = 2
      0,  0,  0,  1,  1,  1,  2,  2,  2,  3,  3,  3, ...] |
      ---------   ---------   ---------   ---------
                   batch_size = 12
```

- `mini_repeat_count` = **G**: 그룹을 만든다. 같은 인덱스가 **연속으로** G 번 나온다.
- `batch_size` = 한 생성 배치에 들어갈 **고유 프롬프트 개수**. `generation_batch_size // G` 다.
- `repeat_count` = 같은 프롬프트 묶음을 다시 흘리는 횟수. `num_iterations × steps_per_generation`.

그래서 실제 스트림은 이렇게 생겼다 (G=2):

```
prompt 스트림 : p0 p0 p1 p1 p2 p2 p3 p3 ...
```

즉 **그룹은 배치 안의 G 개의 연속된 행**일 뿐이고, 별도의 차원이나 별도의 forward 가 아니다.
`_generate_and_score_completions` 도 `prompts = [x["prompt"] for x in inputs]` 로 그냥 받는다 —
이미 복제된 상태로 온다.

### 숫자로 확인

GPU 4장 기준.

| | 기본 스크립트 | 우리 predictor 후보 |
|---|---|---|
| `per_device_train_batch_size` | 1 | 2 |
| `gradient_accumulation_steps` | 1 | 8 |
| `num_generations` (G) | 2 | 4 |
| → `steps_per_generation` | 1 | 8 |
| → `generation_batch_size` | `1×4×1` = **4** | `2×4×8` = **64** |
| 나눗셈 검사 | 4 % 2 = 0 ✓ | 64 % 4 = 0 ✓ |
| **고유 프롬프트 / optimizer step** | 4/2 = **2 개** | 64/4 = **16 개** |
| 생성 시 GPU 당 행 수 | `1×1` = 1 | `2×8` = **16** |
| 학습 시 GPU 당 행 수 | 1 | 2 |

기본 스크립트에서는 GPU 당 1행이라 **G=2 짜리 그룹이 GPU 2장에 걸친다.** 문제는 없다 — 보상을 전
프로세스에서 gather 한 뒤 그룹 정규화하고 다시 자기 몫만 잘라 간다(`process_slice`,
`grpo_trainer.py:542`).

### 정리하면 — 자유도는 둘뿐이다

세는 단위를 **행 = (프롬프트, 생성) 쌍**으로 통일하면 전부 한 줄로 정리된다.

```
micro-step 1회 (전역)  = BPD × num_processes                    행
optimizer step 1회     = BPD × num_processes × GA               행   ← 전역 배치
                       = generation_batch_size                       (기본 설정에서)
                       = 고유 프롬프트 수 × G                          행
```

따라서:

```
optimizer step 당 고유 프롬프트 수 = 전역 배치 행 수 / G
```

**전역 배치와 G 를 정하면 한 업데이트가 보는 고유 디자인 수는 자동으로 결정된다.** 따로 정할 수
있는 값이 아니다. 위 표의 `generation_batch_size=64` 로 보면:

| G | optimizer step 당 고유 디자인 | 그룹 내 비교 |
|---|---|---|
| 2 | 32 | 성기다 (둘 중 하나가 평균 위) |
| 4 | 16 | |
| 8 | **8** | 촘촘하다 |

G 를 키우면 어드밴티지 추정은 좋아지지만 **한 스텝이 보는 디자인 다양성이 반비례로 줄어든다.**
둘 다 원하면 전역 배치 자체를 키워야 하고(BPD 나 GA), 그러면 §3 의 KV 가 선형으로 늘어난다 —
정확히는 BPD 를 키울 때 늘어난다. GA 를 키우는 쪽은 `steps_per_generation` 을 GA 의 약수로 따로
잡아두면 생성 배치를 키우지 않고도 전역 배치만 늘릴 수 있다.

### 단계별 실제 배치 크기 (GPU 하나 기준)

| 단계 | 한 번에 forward 되는 행 수 | SFT 와 비교 |
|---|---|---|
| **생성** (`generate`) | `per_device_train_batch_size × steps_per_generation` | **grad_accum 배 크다** |
| 보상 계산 | (GPU 아님, reward 함수는 CPU) | — |
| **학습** (loss forward/backward) | `per_device_train_batch_size` | 같다 |

생성이 gradient accumulation 단위마다 도는 게 아니라 **`steps_per_generation` 스텝치를 한 번에**
만들어 버퍼에 넣고(`_buffered_inputs`), 이후 accumulation 스텝들이 그 버퍼를 잘라 쓴다
(`split_tensor_dict(generation_batch, steps_per_generation)`). 그래서 생성 단계의 배치가 가장 크고,
위 표의 `BPD=2, grad_accum=8` 이면 GPU 당 16행 — 여기가 메모리 피크다.

### "프롬프트가 같으니 prefill 이 더 싸지 않나" — 지금 경로에서는 아니다

맞는 직관이지만 **이 구현에서는 실현되지 않는다.** TRL 에 중복 제거가 있긴 한데 **vLLM 경로에만**
있다:

```python
# trl/trainer/grpo_trainer.py:1164 — use_vllm 일 때만
ordered_set_of_prompts = all_prompts[:: self.num_generations]      # G 개 중 1개만 남기고
... "n": self.num_generations                                       # vLLM 에 n 개 뽑으라고 맡긴다
```

이 저장소가 쓰는 `_generate_single_turn` 은 `transformers` 의 `generate` 를 직접 부르고,
**복제된 G 행을 그대로 배치에 넣는다**. `num_return_sequences` 도 쓰지 않는다. 결과적으로:

- **prefill 이 G 번 계산된다.** 내용이 같아도 배치의 다른 행이라 attention 이 따로 돈다.
- **ViT 도 G 번 돈다.** `images = [example.get("images") for example in inputs]` 라 이미지도 행마다
  복제되어 들어간다. (SFT 쪽에 넣었던 `qwen_dedup_images` 는 GRPO 경로에 없다.)
- **KV 캐시도 G 배**다. 공유가 없다.

그래서 GRPO 는 고유 샘플당으로 보면 SFT 보다 **비싸다**, 싸지 않다. 직관대로 아끼려면
`--use_vllm True` 를 켜야 한다 — 그러면 프롬프트를 1번만 보내고 vLLM 이 prefix 캐시로 prefill 을
공유한다. 다만 vllm 0.23 은 `torch==2.11` 을 고정하고 `transformers 5.3.*` 을 배제하므로
`jaeho_qwen` 에 그대로 깔 수 없다 (`MODELS.md` 의 환경 분리 참고). 서버 모드
(`--vllm_mode server`)로 별도 환경에 띄우는 것이 현실적인 우회로다.

---

## 3. 메모리는 얼마나 드는가

Qwen3-VL-8B 실제 config 기준 (`L=36, hidden=4096, kv_heads=8, head_dim=128, vocab=151936`).

### 토큰당 KV 캐시 — 생성 단계를 지배한다

```
2 (K,V) × 8 kv_heads × 128 head_dim × 2 bytes × 36 layers = 144 KB / token
                                                          ≈ 141 MB / 1k tokens
```

우리 predictor 의 첫 turn 은 텍스트 ≈660 토큰 + 이미지 20장 × 64 (pooling) ≈ 1,280 토큰
→ 프롬프트 ≈2,000, completion 256 → **시퀀스 ≈2,300**.

| 생성 배치 (GPU 당) | seq 2,300 | seq 4,300 |
|---|---|---|
| 2행 | 0.63 GB | 1.18 GB |
| 4행 | 1.26 GB | 2.36 GB |
| 8행 | 2.53 GB | 4.72 GB |
| 16행 | **5.05 GB** | **9.45 GB** |

### 가중치 — zero3 여도 생성 중에는 통째로 올라온다

| | |
|---|---|
| bf16 가중치 | 14.9 GB |
| zero3 로 4 GPU 분할 | 3.7 GB |
| **`ds3_gather_for_generation=True`(기본) 로 생성 중 모으면** | **14.9 GB (모든 GPU 에서)** |

여기가 진짜 피크다. 학습 중에는 3.7 GB 인데 생성 순간 14.9 GB 로 뛴다. 끄면
(`--ds3_gather_for_generation False`) 생성이 크게 느려진다.

### 학습 가능 파라미터 (SFT 설정을 그대로 가져온다고 가정)

LoRA r=32 (7개 proj × 36층) ≈ 113M + merger ≈ 55M = **약 168M**

| | |
|---|---|
| grads (bf16) | 0.31 GB |
| AdamW states (fp32 ×2 + master) | 1.88 GB |

`freeze_llm True` 라 LLM 본체는 grad 가 없다. zero3 가 이것들도 분할한다.

### logits — `--use_liger_loss True` 가 있는 이유

손실이 completion 토큰마다 logp 를 필요로 하는데, 그냥 계산하면
`rows × completion_len × 151936 × 4 bytes` 가 통째로 뜬다:

| | 256 토큰 | 512 토큰 |
|---|---|---|
| 4행 | 0.58 GB | 1.16 GB |
| 8행 | 1.16 GB | 2.32 GB |

softmax backward 용 사본까지 2~3배로 늘어난다. Liger 는 청크로 계산해 이걸 통째로 만들지 않는다.
**끄지 말 것.**

### 안 드는 것

- **old_per_token_logps 추가 forward 없음.** `num_iterations == 1` 이고
  `steps_per_generation <= gradient_accumulation_steps` 면 `old == current` 라 건너뛴다
  (`grpo_trainer.py:872`). vLLM 을 쓰면 importance sampling 때문에 항상 계산한다.
- **참조 모델 사본 없음** — LoRA 면 `disable_adapter()` 로 베이스를 참조로 쓴다. 애초에
  `beta = 0` 이면 KL 자체를 안 쓴다.

### 합계 — 4×80GB 기준 대략

| 항목 | 학습 중 | 생성 중 |
|---|---|---|
| 가중치 | 3.7 | **14.9** |
| grads + optimizer (분할) | 0.5 | 0.5 |
| KV 캐시 | — | 2.5 (8행 × 2.3k) |
| 활성값 (grad checkpointing on) | 3~6 | — |
| logits (Liger) | 0.2 | — |
| **대략** | **8~11 GB** | **18 GB** |

80GB 카드에는 여유가 많다. 늘릴 여지가 있는 순서는 `num_generations`(2 → 4~8, 신호 품질이
직접 좋아진다) → `per_device_train_batch_size` → `max_completion_length` 다. 다만 **셋 다 생성
배치를 키워 KV 를 선형으로 늘린다**는 점을 기억할 것.

주의: 위 수치는 config 에서 계산한 것이고 실측이 아니다. 실제로는 조각화와 skia 렌더 프로세스가
더 얹힌다. **실행 전에 `--limit` 없이 한 스텝만 돌려 `nvidia-smi` 로 확인할 것.**

---

## 4. 멀티턴 predictor 에 턴별 보상을 줄 수 있는가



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

- **구현 완료** — `--grpo_expand_turns True` (§6). 새 json 을 만드는 대신 `GRPODataset` 이 로드
시점에 펼친다. 원본 파일을 그대로 쓰므로 SFT 와 데이터가 갈라지지 않는다.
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



## 5. 레이아웃 보상은 무엇으로 줄 것인가

`accuracy_reward` 의 문자열 일치는 좌표에는 무의미하다. `train/reward_funcs.py` 에 `_reward` 로
끝나는 함수를 추가하면 자동으로 수집된다. 우리 도메인에서 바로 쓸 수 있는 재료:


| 보상           | 근거                   | 이미 있는 것                                    |
| ------------ | -------------------- | ------------------------------------------ |
| 박스 IoU       | 예측 박스 vs GT 박스       | `*_curated_final.json`                     |
| 줄 수 일치       | GT 폭에서 렌더한 줄 수와 같은가  | `auto_line.wrap_to_box`                    |
| font_size 비율 | GT 대비 ±10% 이내인가      | GT 속성                                      |
| 캔버스 이탈       | 요소가 밖으로 나갔는가         | 계산만 하면 됨                                   |
| 겹침           | 텍스트끼리 잉크가 겹치는가       | `classify_overlaps` 계열                     |
| 형식 유효성       | 파싱되는가, 그룹의 요소를 다 냈는가 | `parsing.sanitize_prediction` 의 `coverage` |


주의할 점 두 가지.

**보상이 후보를 갈라야 한다.** 그룹 안 후보들이 같은 점수를 받으면 어드밴티지가 0 이고 그 스텝은
버려진다. 실제로 우리 파이프라인의 turn 0(배경 1개)은 세 후보가 **바이트 단위로 동일**하게 나온 적이
있다. 그런 turn 은 GRPO 신호가 없다.

**형식 보상을 먼저 건다.** 파싱 실패한 출력에 0 을 주는 함수가 없으면, 모델이 보상을 피해 형식을
망가뜨리는 방향으로 갈 수 있다. `sanitize_prediction` 의 `coverage` 를 그대로 쓰면 된다.

---



## 6. 우리 predictor 용 스크립트

`Qwen-VL-Series-Finetune/scripts/finetune_grpo_predictor.sh` 로 만들어 두었다.

### 무엇을 SFT 에서 가져오고 무엇을 안 가져오나

**가져와야 하는 것 = 체크포인트가 "읽는 법을 배운" 것들.** 하나라도 다르면 SFT 로 만든 모델에게
학습한 적 없는 입력을 주는 셈이 된다.

| | 값 | 출처 |
|---|---|---|
| `visual_pooling` | 64 | `finetune_lora.sh` |
| `image_min/max_pixels` | `16*32*32` / `768*32*32` | 〃 |
| LoRA r/alpha/dropout | 32 / 64 / 0.05 | 〃 |
| `lora_namespan_exclude` | `['lm_head','embed_tokens']` | 〃 |
| freeze vision/llm/merger | True / True / False | 〃 |
| 데이터·프롬프트 포맷 | `predictor_train_IG_order_pixel_sorted_h.json` | 〃 |

**안 가져와도 되는 것 = 순수한 최적화 선택.** 두 학습의 목적함수가 다르다.

- SFT 의 전역 배치 64 는 **샘플** 64개지만, GRPO 의 64 는 **행**(프롬프트×G) 64개다. 같은 숫자가
  다른 뜻이라 그대로 옮기는 것 자체가 의미가 없다.
- 정책 경사의 유효 단위는 `전역 배치 / G` (스텝당 디자인 수)이고, 이 트레이드오프는 SFT 에 없다.
- lr 은 5e-6 — SFT 의 1e-4 를 그대로 쓰면 수렴한 정책이 무너진다.
- `BPD` 는 1 로 낮췄다(SFT 는 2). 생성이 `BPD × GA` 행을 한 번에 돌리므로 GRPO 에서는 `BPD` 가
  메모리에 훨씬 세게 작용한다.

설정: `GLOBAL_BATCH=32, BPD=1, NUM_DEVICES=4, G=4` → `GA=8`, 생성 배치 GPU 당 8행,
optimizer step 당 고유 디자인 8개.

### 이 저장소에 없어서 새로 넣은 것

GRPO 경로는 SFT 경로와 따로 자라서 몇 가지가 빠져 있었다. 전부 조용히 틀리는 종류라 고쳤다.

**0. turn 별 샘플 (`--grpo_expand_turns`, `dataset/grpo_dataset.py`, `params.py`)**

`GRPODataset` 이 `conversations[0:2]` 만 읽어서 **turn 0 만 학습**했다. 디자인당 turn 이 4~10개인데
나머지가 통째로 버려진다 (18,157 샘플 vs 실제 80,604 turn).

§4 의 방법 A 를 데이터셋 레벨에서 구현했다. 새 json 을 만들지 않고 **로드 시점에 펼친다** —
원본 파일을 그대로 쓰므로 SFT 와 데이터가 갈라지지 않는다.

- `self.index` 에 `(example_idx, turn_idx, 누적 이미지 수)` 를 쌓는다
- `__getitem__` 은 turn 0..t-1 을 **user/assistant 교대 구조 그대로** 붙이고 turn t 의 user 로 끝낸다.
  한 user 블록에 뭉뚱그리면 추론 때 모습과 달라진다.
- 이미지는 turn 순서대로 소비되므로 앞에서부터 누적 개수만큼 자르고, 프롬프트의
  `<|vision_start|>` 개수와 **assert** 로 대조한다

플래그를 끄면 (기본) 예전처럼 turn 0 하나만 쓴다.

검증: 18,157 디자인 → **80,604 샘플**(gpt turn 총합과 일치), 디자인 0 의 5개 샘플에서 user/assistant
블록 수가 1..5 로 늘고, 각 샘플의 정답이 그 turn 의 GT 이며 직전 turn 의 답이 프롬프트에 들어있다.

**1. `visual_pooling` 미지원** (`params.py`, `train_grpo.py`, `trainer/grpo_trainer.py`)

`GRPOArguments` 에 필드 자체가 없었고 모델 로더에도 안 넘어갔다. 그대로 돌리면 pooling 없이 학습돼
체크포인트가 배운 것과 다른 수의 시각 토큰을 보게 된다. 추가한 것:

- `GRPOArguments.visual_pooling` 필드
- `train_grpo.py` 가 `load_qwen_vl_generation_model(..., visual_pooling=...)` 로 전달
- `QwenGRPOTrainer._process_with_visual_pooling` — SFT 는 데이터셋에서 `collapse_image_token_runs`
  를 부르는데 GRPO 는 트레이너에서 토크나이즈하므로 거기서 해야 한다. `collapse_image_token_runs`
  가 패딩 없는 시퀀스 1개만 받으므로 프롬프트를 한 줄씩 처리한 뒤 left-pad 로 다시 묶는다.
  `pixel_values`/`image_grid_thw` 는 **풀링 전 실제 값**을 유지한다(풀링은 vision tower 뒤 모델 안에서).

**2. 이미지/슬롯 개수 불일치** (`dataset/grpo_dataset.py`)

`sources["image"]` 는 **모든 turn** 의 이미지인데 GRPO 는 `conversations[0]` 만으로 프롬프트를
만든다. 그래서 실측 **60개 중 59개**에서 이미지가 슬롯보다 많았다 (예: 이미지 37장 vs 슬롯 20개).
프로세서는 이걸 그냥 받아서 37장분 패치를 만들고, 나중에 forward 가
`Image features and image tokens do not match` 로 죽는다. 프롬프트의 `<|vision_start|>` 개수만큼만
남기도록 잘랐다.

### 검증한 것

```
turn 확장                    18,157 디자인 → 80,604 샘플 (gpt turn 총합과 일치)
이미지/슬롯 일치              59/60 불일치 → 0/60 (확장 후에도 전 구간 assert 통과)
풀링된 프롬프트로 forward     OK (595토큰 이미지 → 64, 16토큰 이미지는 pass-through)
전체 생성 경로               forward OK, generate OK
  turn 0 (20 이미지, 1590토큰) / 마지막 turn (37 이미지, 3544토큰) 둘 다
```

확장된 샘플의 길이(실측 300개, pooling 64) — 뒤쪽 turn 이 히스토리를 다 지고 가므로 turn 0 만으로는
상한이 안 나온다:

| | min | median | p95 | max |
|---|---|---|---|---|
| 프롬프트 토큰 | 751 | 1,925 | 4,150 | **5,189** (turn 6) |
| completion 토큰 | 28 | 84 | 322 | **1,011** |

→ `--max_prompt_length 8192`, `--max_completion_length 1280`. 기본값 512/256 이면 거의 전부 잘린다.

마지막 검증은 데이터셋 → 프롬프트+이미지 → 프로세서(+collapse) → 모델까지 GRPO 생성이 실제로 밟는
경로 그대로다.

### 아직 남은 것

**보상 함수가 placeholder 다.** `train/reward_funcs.py` 의 `accuracy_reward`(GT 문자열 정확 일치)와
`format_reward`(`<think>` 태그 정규식)는 레이아웃에 아무 의미가 없다. 지금 돌리면 GT 문자열을
그대로 베끼는 방향과 우리가 쓰지도 않는 태그 포맷으로 모델을 민다. §5 를 보고 교체할 것.
`load_reward_funcs` 가 그 모듈의 `*_reward` 를 **전부** 자동 수집하므로 **지우는 것도 추가만큼
중요하다**.

**`--model_id` 는 merge 된 모델이어야 한다.** `train_grpo.py` 는 `--model_id` 위에 새 LoRA 를 얹을
뿐 기존 어댑터를 이어받는 경로가 없다. SFT 어댑터를 먼저 가중치에 구워 넣어야 한다
(스크립트 상단 주석에 명령이 있다).

---

## 7. 실행 전 점검표

`finetune_grpo_predictor.sh` 가 이미 반영한 것:

- [x] `--max_prompt_length 3072` — 실측 821~1817 토큰 (§6). 기본 512 는 거의 전부 자르고, 잘리는
      쪽이 프롬프트 **뒤**라 target group 과 assistant 헤더가 날아간다
- [x] `image_min/max_pixels` 를 `32*32` 기준으로 (`28*28` 은 Qwen2.5-VL)
- [x] `--visual_pooling 64` — GRPO 경로에 없어서 구현해 넣었다
- [x] `--num_generations 4` — 기본 2 는 그룹의 최소값
- [x] 이미지/슬롯 개수 일치 (`grpo_dataset.py` 수정)

돌리기 전에 **직접 해야 하는 것**:

- [ ] `--model_id` 를 merge 된 SFT 모델로 (LoRA 체크포인트를 그대로 주면 SFT 결과가 사라진다)
- [ ] `reward_funcs.py` 교체 — 지금 것은 레이아웃에 무의미하다
- [ ] 형식 보상을 최소 하나 포함 (파싱 실패에 0점). 없으면 보상을 피해 형식을 망가뜨리는 쪽으로 간다
- [ ] `reward_funcs.py` 의 `*_reward` 는 **전부** 자동 수집된다 — 실험용 함수를 남겨두면 그것도
      학습에 들어간다. 지우는 것도 추가만큼 중요하다
- [ ] 한 스텝 돌려 `nvidia-smi` 로 실제 메모리 확인 (§3 수치는 config 계산값이다)

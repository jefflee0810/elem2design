# 세 모델 갈아끼우기

`PIPELINE_NEW` 는 planner / predictor / judge 세 모델을 쓰고, 셋 다 다른 체크포인트로 바꿀 수 있다.
predictor 는 orchestrator 프로세스 안에서 로드되므로 플래그 하나로 끝나지만, planner 와 judge 는
따로 띄운 서버라 **플래그가 "무엇을 쓰겠다"는 선언이 아니라 "무엇이 답하고 있는지" 검증**으로
동작한다. 어제 띄운 서버에 대고 스윕을 돌리는 실수가 결과를 다 보고 나서야 드러나기 때문이다.

| | 어디서 실행 | env | 모델 지정 |
|---|---|---|---|
| planner | HTTP 서버 (:18010, 자동 기동) | `jaeho_qwen` | `--planner-model` (+ `--planner-gpu`) |
| predictor | orchestrator 안 | `jaeho_qwen` 또는 `e2d` | `--predictor-backend` + `--predictor-model` |
| judge | vLLM 서버 (:18011) | `e2d_junhwan` | 서버: `JUDGE_MODEL`/`JUDGE_NAME` · 파이프라인: `--judge-model` (검증) |

planner 는 원래 `e2d_junhwan` 이었는데 `jaeho_qwen` 으로 옮겼다. 둘 다 transformers 5.3.0 이고
temperature 0 에서 같은 요청에 **문자 단위로 동일한 plan** 을 냈다. judge 만 따로 남는 이유는
아래 "judge 를 합칠 수 없는 이유" 참고.

---

## 현재 기본값

```
planner    /mnt/sda1/junhwan/POSTERGEN/checkpoints/
             qwen3vl-8b-planner-w-retrieve-new-data-vision-frozen-6ep-b3
predictor  /mnt/storage/jaeho/Trained_models/Qwen3-VL-8B-Instruct/
             PIPELINE_NEW_PIXEL/checkpoint-3124          (--predictor-backend qwen, 기본)
judge      Qwen3.5-9B                                    (served name qwen3.5-9b-judge)
           Qwen3.5-27B 는 52GB 라 GPU 2장 (--gpus 6,7 → tensor-parallel-size 2)
```

`/mnt/ssd1` 은 재부팅 후 `/mnt/sda1` 로 바뀌었다. 예전 경로를 참조하는 곳이 남아 있으면 죽는다.

---

## 실행

```bash
# judge 서버만 미리 (planner 는 파이프라인이 띄웠다가 내린다)
bash PIPELINE_NEW/servers/run_judge.sh --gpus 6 &
bash PIPELINE_NEW/servers/run_judge.sh \
    --model /data/jaeho/huggingface/hub/models--Qwen--Qwen3.5-27B --gpus 6,7 &

conda activate jaeho_qwen
python PIPELINE_NEW/run_pipeline.py \
    --split test --first-n 100 --n 3 \
    --planner-gpu 4 --predictor-gpu 5 \
    --predictor-backend qwen \
    --predictor-model /mnt/storage/jaeho/.../checkpoint-3124 \
    --planner-model /mnt/sda1/junhwan/POSTERGEN/checkpoints/qwen3vl-8b-planner-w-retrieve-new-data-vision-frozen-6ep-b3 \
    --judge-model qwen3.5-9b-judge \
    --out-dir /data/jaeho/jaeho/RESULTS/PIPELINE_TEST/run5
```

planner 를 미리 띄워 두고 재사용하려면(여러 실행을 연달아 돌릴 때 모델 재로드를 아낀다):

```bash
PLANNER_GPU=4 PLANNER_MODEL=/path/to/planner bash PIPELINE_NEW/servers/run_planner.sh &
python PIPELINE_NEW/run_pipeline.py ... --planner-url http://127.0.0.1:18010
```

`conda run` 을 쓰면 안 된다 — `--n` 을 자기 `--name` 의 약자로 오인해서 죽는다.

`--planner-model` 은 자동 기동일 때는 그 체크포인트로 띄우라는 뜻이고, `--planner-url` 과 함께
주면 그 서버가 정말 그걸 서빙하는지 확인하고 아니면 멈춘다. `--judge-model` 은 항상 후자다.

### run_judge.sh 인자

| 인자 | 기본 | |
|---|---|---|
| `--model` | Qwen3.5-9B | 가중치 디렉터리. `models--*` 형태의 hub 디렉터리를 주면 `snapshots/<hash>` 를 알아서 찾는다 |
| `--gpus` | 6 | 쉼표로 나열. **개수가 그대로 `--tensor-parallel-size`** 가 된다 |
| `--name` | 디렉터리에서 도출 | 파이프라인이 `--judge-model` 로 부르는 id. `models--Qwen--Qwen3.5-27B` → `qwen3.5-27b-judge` |
| `--util` | 0.85 | `--gpu-memory-utilization` |
| `--max-len` | 16384 | `--max-model-len` |
| `--port` | 18011 | |

그 뒤의 인자는 `vllm serve` 로 그대로 넘어간다. 예전의 `JUDGE_GPU=` / `JUDGE_MODEL=` 환경변수도
여전히 동작한다.

27B 는 GPU 2장에서 41.6GB/49.1GB 씩 쓴다. 더 긴 컨텍스트가 필요하면 `--max-len` 을 올리되
`--util` 여유를 확인한다.

---

## predictor 백엔드 두 가지

| | `qwen` (기본) | `llava` |
|---|---|---|
| 모델 | Qwen3-VL-8B + LoRA | LLaVA-Llama-3.1-8B + LoRA |
| env | `jaeho_qwen` (transformers 5.3.0) | `e2d` (transformers 4.44.2) |
| 좌표 출력 | **픽셀** (`"left":216`) | **pos token** (`"left":"pos_40"`) |
| 세션 | `predictor_session_qwen.py` | `predictor_session.py` |

두 env 를 합칠 수 없다. `llava_llama.py` 의 `forward` 가 `return_dict` / `output_attentions` 를
`super().forward` 로 넘기는데 transformers 5.3.0 이 그 인자들을 없앴다.

좌표 형식이 달라도 **파싱·렌더는 손댈 것이 없다**. `parsing._clamp_pos` 는 숫자를 그대로 통과시키고
`unmap_pos_tokens` 는 문자열에 `pos_` 가 없으면 no-op 이다.

---

## Qwen predictor 를 새로 붙일 때 맞춰야 하는 것

학습 설정과 하나라도 어긋나면 모델이 본 적 없는 입력을 받는다. checkpoint-3124 의 값은
wandb 기록(`run-20260813_192235`)에서 확인했다.

**1. 프롬프트 문자열** — 학습은 turn 마다
`<|im_start|>user\n…<|im_end|>\n<|im_start|>assistant\n` 를 만들고 **system 메시지가 없다**
(Qwen3-VL 은 기본 system 을 안 쓴다). `planner_server.build_prompt` 가 이미 이 형식이라 그대로
재사용한다. `apply_chat_template` 을 쓰면 system 블록이 끼어들어 분포가 어긋난다.

**2. 이미지 크기** — `image_min_pixels 16384`, `image_max_pixels 786432`, patch 16, 그리고
processor 에 `do_resize=False`. `get_image_info` 가 이미 리사이즈했으므로 두 번 하면 패치 격자가
달라진다.

**3. visual pooling** — 학습은 `--visual_pooling 64` 였다. 이건 두 가지 일을 한다:
merger 출력을 이미지당 64토큰으로 줄이고, `<|image_pad|>` 런도 같은 길이로 줄인다.
forward 패치는 앞쪽만 하므로 **추론에서 `collapse_image_token_runs` 를 직접 불러야 한다.**
빠뜨리면 런은 원래 길이인데 feature 는 64개라
`Image features and image tokens do not match` 로 죽는다.

**4. sys.path** — `/home/cvlab19/project/jaeho/Qwen-VL-Series-Finetune/src` **만** 올린다.
junhwan 의 POSTERGEN 저장소에도 같은 이름의 `train` / `dataset` 패키지가 있어서 먼저 들어간 쪽이
이긴다. predictor 는 자기를 학습시킨 코드로 풀려야 하므로 planner 와 프로세스를 분리해 둔다.

---

## `jaeho_qwen` 환경 준비

이미 있던 것: skia 144, torch 2.8.0, transformers 5.3.0, peft, qwen_vl_utils, datasets, accelerate.

```bash
conda run -n jaeho_qwen pip install fastapi uvicorn
conda run -n jaeho_qwen pip install --no-deps -e /home/cvlab19/project/jaeho/elem2design/dataset/src
conda run -n jaeho_qwen pip install --no-deps -e /home/cvlab19/project/jaeho/elem2design/thirdparty/opencole
```

**`--no-deps` 가 핵심이다.** 빼면 의존성 해결이 transformers 를 4.x 로 되돌려서 Qwen 모델이
로드되지 않는다.

**`.pth` 로 경로만 추가하는 방법은 안 된다.** `run_pipeline.py` 가 `sys.path.insert(0, PIPELINE_NEW)`
를 하는데 `PIPELINE_NEW/common` 과 `dataset/src/common` 이 둘 다 `__init__.py` 를 가진 정규
패키지라 앞선 쪽이 이기고, `common.io` 를 못 찾는다. editable 설치는 MetaPathFinder 를 등록해서
경로 순서와 무관하게 잡아준다 — `e2d` 가 동작하는 이유가 이것이다.

---

## judge 를 합칠 수 없는 이유

vllm 0.23.0 의 metadata 가 이렇게 못박는다:

```
Requires-Dist: torch==2.11.0
Requires-Dist: transformers!=5.0.*,...,!=5.3.*,...,>=4.56.0
```

`jaeho_qwen` 은 torch 2.8.0 이고 predictor 는 transformers 5.3.0 을 쓴다. vllm 을 넣으면 torch 가
올라가고 transformers 는 배제 대상이라, **vllm 과 Qwen predictor 는 한 env 에 공존할 수 없다.**
`e2d_junhwan` 은 vllm 0.23.0 + transformers 5.3.0 으로 그 핀을 위반한 상태이고 서빙은 되지만,
의도한 조합이 아니라 설치 순서로 생긴 것이므로 재현하지 않는다.

judge 는 별도 프로세스·별도 GPU 이고 HTTP 로만 붙으므로 env 가 달라도 운영상 불편이 없다.

---

## 렌더러

세 모델과 별개로, 렌더는 `PIPELINE_NEW/common/renderer_env.py` 가 import 시점에 고정한다:

```
OPENCOLE_WRAP_TEXT=1  OPENCOLE_EXTRA_FONTS=1   (APPLY_OPACITY 은 unset)
```

학습 캔버스가 그 조합으로 렌더됐다. `APPLY_OPACITY` 를 켜면 렌더러가 `example["opacity"]` 를 읽는데
예측에는 그 필드가 없어서 예전에 `render()` 전체가 `KeyError('opacity')` 로 죽었고, 파이프라인은
**"성공"이라 보고하면서 순백 이미지를 냈다.** `crello.util.convert_for_renderer` 가 1.0 을 채우도록
고쳐 두었으므로 이제는 켜도 죽지 않지만, 예측에 적용할 opacity 자체가 없어 효과도 없다.

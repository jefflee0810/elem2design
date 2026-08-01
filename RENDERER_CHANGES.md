# opencole 렌더러 변경분과 사용법

`thirdparty/opencole/opencole/renderer/` 의 upstream 대비 변경은 **3개 파일, +174 / −7 줄**이고
전부 **환경변수 플래그**로 통제된다. 배경 조사와 기각된 가설은 [`RENDERER.md`](RENDERER.md) 참고.

## 한눈에

| 플래그 | 기본값 | 켜면 |
|---|---|---|
| `OPENCOLE_WRAP_TEXT` | **ON** | 텍스트를 **박스 너비에 맞춰 줄바꿈**해서 그림 |
| `OPENCOLE_EXTRA_FONTS` | off | 폰트 5종을 Montserrat 폴백 대신 **비슷한 폰트로 매핑** |
| `OPENCOLE_APPLY_OPACITY` | off | 요소별 `opacity` 를 **실제로 적용**(반투명 렌더) |

> ⚠ 셋 다 **import 시점**에 읽는 모듈 상수다. `import` 보다 **먼저** 설정해야 한다.
> 파이썬 안에서 켜려면 `os.environ.setdefault(...)` 를 렌더러 import 위에 둘 것.

지금 뭐가 켜져 있는지 확인:

```bash
python -c "
from opencole.renderer.renderer import WRAP_TEXT, APPLY_OPACITY
from opencole.renderer.fonts import EXTRA_FONT_MAP_ENABLED
print(f'WRAP={WRAP_TEXT}  OPACITY={APPLY_OPACITY}  EXTRA_FONTS={EXTRA_FONT_MAP_ENABLED}')"
```

---

## 1. `OPENCOLE_WRAP_TEXT` — wrap-to-fit (기본 ON)

`renderer.py` +`auto_line.py`

upstream 렌더러는 **감지도 자르지도 않는다**. 줄은 텍스트의 `\n` 으로만 나뉘고, 긴 텍스트는 박스를
그냥 넘어가 옆 요소와 겹친다. (crello 원본은 넘치는 부분을 박스에서 **자른다**.)

켜면 각 텍스트 요소를 그리기 직전에 `auto_line.wrap_to_box()` 로 **박스 너비에 맞춰 다시 감는다.**

**왜 기본 ON 인가.** 처음에는 "데이터에 `\n` 을 굽는" 방식을 썼지만, 그건 **줄 수라는 레이아웃 정보를
정답에 넣는 것**이라 폐기했다. 큐레이션 데이터(`*_curated_final.json`)는 crello 원래 줄 구조를 그대로
두고 **줄바꿈이 박스에서 나오도록** 만들어졌다. 따라서 그 데이터로 학습한 모델은 **반드시 wrap 을 켜고
렌더해야** 하며, 끄면 글자가 다른 줄에 놓인다.

### `wrap_to_box` 가 기존 `wrap_text_to_fit_box` 와 다른 점

| | `wrap_text_to_fit_box` (upstream) | `wrap_to_box` (추가) |
|---|---|---|
| 명시적 `\n` | 공백으로 평탄화된 텍스트에 쓰임 → `"GO\nGREEN"` 파괴 | **보존**하고 줄마다 따로 감음 |
| 첫 단어가 박스보다 넓을 때 | `lines.append("")` 로 **빈 줄**을 만들어 텍스트가 한 줄 내려감 | CSS 처럼 그 줄에 그대로 넘침 |
| 폭 측정 | — | `text_utils.make_text_blob` 과 **동일한 skia 메트릭**(폰트 대체 포함), 캐시 |

폭 측정이 실제 렌더와 같은 경로라서 **줄이 끊기는 지점이 그려지는 결과와 일치**한다.

### 요소별 예외 — `nowrap`

crello 가 일부러 넘겨서 자르는 요소가 있다. 큐레이션 편집의 `nowrap` 이 그 예외이고,
`build_final_boxes.py` 가 이 값을(에디터가 안 건드린 요소는 `clip_review/decisions.tsv` 의 `keep` 을)
본다. **렌더러 자체에는 요소별 스위치가 없다** — 파이프라인이 그 요소만 원래 텍스트로 렌더한다.

### 구현 메모

per-character 맵(`text_line`/`text_color`/`font_bold`/`font_italic`)은 텍스트 길이에 맞물려 있어서,
감은 뒤 **다시 생성**한다(`_wrapped_text_maps`). 맵이 균일하지 않은 요소(= span 별로 색/굵기가 다른
경우)는 스타일을 잃게 되므로 **감지 않고 넘어간다**.

---

## 2. `OPENCOLE_EXTRA_FONTS` — 폰트 매핑 5종 (기본 off)

`fonts.py`

opencole 폰트 세트에 없는 5개 패밀리가 일반 폴백(Montserrat)으로 떨어져 모양이 완전히 달라진다.
켜면 성격이 비슷한 폰트로 보낸다.

```
Superclarendon   → Roboto Slab        (Clarendon 계열 슬랩 세리프)
Breathe          → Permanent Marker   (굵은 손붓)
Breathe Press    → Permanent Marker
Knewave          → Bangers            (굵은 브러시/그래피티)
Knewave Outline  → Bungee Outline
```

**기본 off 인 이유:** 이 매핑 이전에 학습된 체크포인트는 저 패밀리를 Montserrat 로 본다. 조용히 켜면
추론 렌더가 학습과 어긋난다. 영향 범위는 crello **test 62 / 2,375 디자인, train 196 / 19,095**.

---

## 3. `OPENCOLE_APPLY_OPACITY` — 투명도 적용 (기본 off)

`renderer.py`

crello 는 요소마다 `opacity` 를 갖고 있는데 **upstream 렌더러는 한 번도 읽지 않았다**
(텍스트는 `TextElement` 에 안 넘겨 기본 1.0, 이미지는 paint 없이 draw). 그래서 반투명 장식이
전부 불투명하게 그려진다. 켜면 텍스트는 `TextElement(opacity=...)`, 이미지는
`drawImageRect(paint=skia.Paint(Alphaf=...))` 로 넘어간다.

**좌표에는 영향이 없다** — 픽셀만 바뀐다. 겹침 오탐의 약 10% 원인이었다.

> skia 함정: `drawImageRect` 는 `options` 를 먼저 위치인자로 받으므로 `paint=` 를 **키워드로** 줘야 한다.

---

## 활용법

### 프로파일 (권장)

```bash
source setup_env.sh <profile>
```

| 프로파일 | WRAP | EXTRA_FONTS | OPACITY | 언제 |
|---|---|---|---|---|
| `curated` | ON | on | off | **새 데이터 학습·추론** (`*_curated_final.json` + `crello_images_revised`) |
| `original` / `infer` | **off** | off | off | **큐레이션 이전 체크포인트** 추론 |
| `curation` | ON | on | off | 큐레이션 파이프라인 재현 |
| `faithful` | ON | on | on | crello 에 가장 가까운 렌더 (분석·시각화) |

시작하면 요약이 찍힌다:

```
[e2d] renderer  : WRAP_TEXT=ON  EXTRA_FONTS=1  APPLY_OPACITY=off
```

### 일회성

```bash
OPENCOLE_WRAP_TEXT=0 python llava/infer/infer.py ...     # wrap 끄기
OPENCOLE_APPLY_OPACITY=1 python <분석 스크립트>            # 투명도만 추가로
```

끄는 값은 `0` / `false` / `no` / `off`. **빈 값(`export OPENCOLE_WRAP_TEXT=`)은 unset 과 같아 ON 이다** —
빈 값이 조용히 꺼버리는 사고를 막으려고 이렇게 했다.

### 파이썬 안에서

```python
import os
os.environ.setdefault("OPENCOLE_WRAP_TEXT", "1")   # 반드시 import 위에
from opencole.renderer.renderer import ExampleRenderer
```

---

## 작업별 선택

| 하려는 것 | 설정 |
|---|---|
| 큐레이션 데이터로 학습 / 그 체크포인트로 추론 | `curated` |
| 예전 체크포인트로 추론 (재현) | `original` |
| tight bbox 재추출, 잉크 겹침, 가림 탐지 | `curation` |
| crello preview 와 눈으로 비교 | `faithful` |
| upstream opencole 그대로 | `OPENCOLE_WRAP_TEXT=0` + 나머지 unset |

---

## 주의할 것

- **import 시점에 고정된다.** 스크립트 중간에 `os.environ[...] = ...` 해도 안 먹는다.
- **체크포인트와 플래그를 맞춰라.** 학습 때와 다른 조합으로 추론하면 렌더가 어긋난다. 큐레이션 데이터로
  학습했으면 wrap 은 반드시 켠 상태여야 한다.
- **`render_revised_images.py` 는 wrap 이 꺼져 있으면 거부한다** (조용히 틀린 이미지를 만드는 대신
  `OPENCOLE_WRAP_TEXT is off -- the curated boxes assume wrap-to-fit` 로 종료).
- **좌표 의미는 안 바뀌었다.** `(left, top)` 은 여전히 **그리기 원점**이고 baseline 은 `top + |ascent|`,
  `height` 는 텍스트 레이아웃에 안 쓰인다(회전 pivot 에만). 이 3개 플래그는 그 규칙을 건드리지 않는다.

# OpenCOLE 렌더러 노트 (crello 레이아웃 렌더링)

이 repo가 쓰는 **opencole 렌더러의 동작·한계·설정 플래그**를 정리한 문서. 레이아웃 좌표가 실제 픽셀로
어떻게 변환되는지, crello 원본(`preview`)과 어디서 달라지는지, 어떤 상황에 어떤 플래그를 켜야 하는지를 다룬다.

> **변경분 요약과 사용법만 필요하면 → [`RENDERER_CHANGES.md`](RENDERER_CHANGES.md).**
> 이 문서는 배경 조사(동작 분석·기각된 가설·갭 표)를 담는다.

관련 문서 (중복 없이 링크):
- **upstream 대비 변경 3개 + 프로파일 선택 → [`RENDERER_CHANGES.md`](RENDERER_CHANGES.md)**
- tight bbox를 좌표로 쓸 때의 ink-anchor 렌더링 → [`TIGHT_BBOX_INK_ANCHOR.md`](TIGHT_BBOX_INK_ANCHOR.md)
- word-wrap 갭 조사/적용 범위 → [`dataset/dataset/curation/word_wrap_analysis.md`](dataset/dataset/curation/word_wrap_analysis.md)
- 텍스트 겹침 분석 → [`dataset/dataset/curation/overlap_analysis.md`](dataset/dataset/curation/overlap_analysis.md)
- 추론/학습 커맨드 → [`INFERENCE.md`](INFERENCE.md)

> 렌더러 실체는 **repo 안의 vendored 복사본**이다: `thirdparty/opencole/opencole/renderer/`.
> `import opencole` 은 site-packages가 아니라 이 경로로 resolve된다(확인함) — 즉 이 파일들을 고치면 즉시 반영된다.

---

## 0. 원본(upstream) 대비 변경점 — 한눈에

`thirdparty/opencole`는 vendored 복사본이라 로컬 수정이 들어가 있다. **모든 수정은 env 플래그로 gate 되어
있고 전부 기본 OFF**다 → **env를 아무것도 주지 않으면 동작이 upstream 원본과 완전히 동일**하다.

| 항목 | **원본 = 기본(플래그 OFF)** | 플래그 ON | 켜는 법 |
|---|---|---|---|
| 미지원 폰트 5종<br>(Superclarendon, Breathe, Breathe Press, Knewave, Knewave Outline) | **Montserrat로 폴백** | Roboto Slab / Permanent Marker / Bangers / Bungee Outline로 매핑 | `OPENCOLE_EXTRA_FONTS=1` |
| 요소 `opacity` | **완전히 무시**<br>(텍스트는 1.0 고정, 이미지는 paint 없이 draw) | 텍스트·이미지 모두 알파 적용 | `OPENCOLE_APPLY_OPACITY=1` |

검증 (같은 디자인, 원본 opacity vs 전부 1.0 강제 렌더의 `max_pixel_diff`):

| | 폰트 플래그 | opacity 플래그 |
|---|---|---|
| OFF (기본) | Righteous delta +34.2px = ON과 **동일** | diff **0** (무시됨) |
| ON | Breathe delta +55.8 → **−26.2px** | diff **86** (반영됨) |

변경 파일 (`git diff --stat`):

| 파일 | 변경 | 비고 |
|---|---|---|
| `renderer/fonts.py` | **+18 / −0** | 순수 추가 (기존 매핑 무손상) |
| `renderer/renderer.py` | +30 / −1 | 삭제된 1줄(`drawImageRect`)은 `else` 분기로 그대로 보존 |
| `llava/infer/infer.py` | +137 / −8 | 렌더러 아님. `--model_base` 인자 + adapter_config의 base 경로가 사라졌을 때 `$HF_HOME` 아래에서 자동 복구 |

> 데이터(json) 쪽 변경 — tight bbox / newline 정규화 / wrap 정렬 — 은 **렌더러와 무관**하다.
> `--data_path`로 어떤 json을 주느냐로만 결정된다.

---

## 1. 누가 렌더러를 쓰나

| 사용처 | 코드 | 비고 |
|---|---|---|
| **추론/평가** | `crello/util.py:render()` ← `llava/infer/infer.py` | 멀티턴에서 **매 턴 렌더 후 그 이미지를 다음 턴 입력으로 피드백** |
| 데이터셋 이미지 생성 | `dataset/src/crello/render.py` | `crello_images`(ele_*.png / layer_*.png) 생성 |
| curation | `extract_tight_bbox.py`, `compute_ink_overlap.py`, `finalize_render_text.py`, `fix_shadow_wrap.py` | 흑/백 color-flip으로 잉크 마스크·tight bbox 추출 |

**중요**: 추론 중에도 렌더러가 돌기 때문에, 렌더러 동작을 바꾸면 **학습 때 본 이미지와 달라진다.**

---

## 2. 텍스트 렌더 메커니즘 (핵심)

`ExampleRenderer.render()` → 요소마다:

```python
canvas.translate(left, top)                      # 요소 박스 좌상단으로 이동
if angle: canvas.rotate(angle, width/2, height/2) # 회전 pivot = 박스 "중심"
text_utils.render_text(canvas, font_manager, element)
```

`render_text()` → 줄마다:
```python
y = line_index * fontSize * lineHeight            # 첫 줄은 y = 0
x = get_textalign_offset(textAlign, width, blobs) # left=0 / center·right일 때만 width 사용
render_text_fill(...)  ->  canvas.drawTextBlob(blob, x=x, y=y - metrics.fAscent)
```

여기서 중요한 성질들:

1. **`(left, top)`은 박스가 아니라 "그리기 원점"**이다. skia의 `fAscent`는 음수라 `y - fAscent = y + |ascent|`
   → **baseline = top + |ascent|**, 따라서
   **잉크 상단 = top + (|ascent| − capHeight)** = 박스 top보다 **ascent gap 만큼 아래에서 시작**한다.
2. **자동 줄바꿈(word-wrap) 없음.** 줄은 `lineMap`(=`text_line`) 또는 텍스트의 명시적 `\n`으로만 나뉜다.
   crello 원본은 박스 너비로 wrap하므로 여기서 갭이 생긴다(§4).
3. **`height`는 텍스트 레이아웃에 전혀 안 쓰인다.** `width`도 center/right 정렬에만 쓰이고 wrap엔 안 쓰인다.
4. **박스 클리핑 없음.** 넘치는 텍스트는 그대로 캔버스 밖까지 그려진다.
5. 회전 pivot이 **박스 중심**이라, 박스를 옮기면(예: tight box로 교체) 회전 텍스트의 잉크 위치가 달라진다.

### 2.1 ascent offset 실측

"예측한 bbox대로 그렸는데 텍스트가 살짝 아래에서 시작한다"는 현상은 위 1번이 원인이다. 폰트 매핑
플래그(§5)와 **무관**하다 — 영향 없는 폰트는 플래그 on/off가 완전히 동일하다:

| 폰트 | font_size | 플래그 OFF | 플래그 ON |
|---|---|---|---|
| **Righteous** (플래그 영향 없음) | 186 | **+34.2 px** | **+34.2 px** (동일) |
| Breathe (`5a017449`) | 337 | +55.8 px | **−26.2 px** |
| Breathe (`5acf74ec`) | 165 | +26.9 px | **−12.1 px** |

*delta = 잉크 시작 y − 박스 top. Righteous 기준 폰트 크기의 약 18%.*

플래그가 바꾸는 건 **서체 자체**(Breathe→Permanent Marker)이고, 서체가 바뀌면 ascent 메트릭이 달라져서
delta도 바뀐다(심지어 음수 = 박스 위로 삐져나옴). 즉 **offset의 원인이 아니라 부수효과**다.

### 2.2 이 offset이 문제인가?

- **loose(원본 crello) 박스로 학습한 모델** → GT 렌더도 똑같은 offset을 가지므로 **일관된 동작. 문제 아님.**
- **tight(잉크) 박스를 예측하는 모델** → 예측 좌표를 그대로 원점으로 쓰면 offset이 **덧붙어** 더 내려간다.
  → `O = tight − delta`로 원점을 보정하는 **ink-anchor 렌더링** 필요. 상세: [`TIGHT_BBOX_INK_ANCHOR.md`](TIGHT_BBOX_INK_ANCHOR.md)

---

## 3. 렌더 출력 포맷

`renderer.render()`는 **JPEG로 하드코딩**되어 있다. tight bbox처럼 픽셀 정밀도가 필요하면 JPEG의 8×8 블록
아티팩트가 박스를 부풀리므로, curation 스크립트는 `encode_surface`를 PNG로 몽키패치한다
(`extract_tight_bbox.py --lossless`, `fix_shadow_wrap.py`는 항상 lossless).

---

## 4. crello 원본(`preview`)과의 충실도 갭

데이터엔 정보가 있는데 렌더러가 안 쓰거나, crello 렌더러와 동작이 다른 지점들:

| # | 갭 | 상태 | 비고 |
|---|---|---|---|
| 1 | **빈 줄(`\n\n`)** — crello는 거의 간격 없이, opencole은 줄 높이 하나를 통째로 | ✅ **해결** | `normalize_newlines.py` (preview 오라클), 텍스트 겹침 −37% |
| 2 | **word-wrap** — opencole이 안 감아서 텍스트가 박스를 넘침 | ✅ **해결 (기본 ON)** | `OPENCOLE_WRAP_TEXT` 기본값이 ON. 줄바꿈을 데이터에 굽지 않고 **박스 너비에서 나오게** 한다(§6). 요소별 예외는 큐레이션의 `nowrap` |
| 3 | **opacity** — 반투명 텍스트·이미지가 solid로 | ⚙️ **플래그** | 원래 `renderer.py`가 `example["opacity"]`를 **한 번도 읽지 않았다**(텍스트는 `TextElement`에 안 넘겨 기본 1.0, 이미지는 paint 없이 draw). 겹침 오탐의 약 10% 원인 → `OPENCOLE_APPLY_OPACITY`(§5.2) |
| 4 | **font-weight / style** | ❌ 불가 | crello 4.0.0 데이터에 weight 필드 자체가 없음 → 전부 regular로 렌더 |
| 5 | **미지원 폰트** | ⚙️ **플래그** | 5개 패밀리가 Montserrat로 폴백 → `EXTRA_FONT_MAP`(§5) |

추가로 `text_line` 필드는 crello 4.0.0 원본에 **없고** `convert_for_renderer` 단계에서 trivial하게 생성되므로,
crello의 실제 줄 배치 정보는 데이터에 남아있지 않다(그래서 §4-2가 어렵다).

---

## 5. 런타임 플래그 (둘 다 기본 OFF)

### 5.1 `OPENCOLE_EXTRA_FONTS` — 미지원 폰트 매핑

`thirdparty/opencole/opencole/renderer/fonts.py`

opencole 폰트 세트에 없는 5개 패밀리를 가장 가까운 서체로 보내는 매핑:

| crello 폰트 | 매핑 |
|---|---|
| Superclarendon | Roboto Slab |
| Breathe / Breathe Press | Permanent Marker |
| Knewave | Bangers |
| Knewave Outline | Bungee Outline |

**기본 OFF다.** 켜려면 `OPENCOLE_EXTRA_FONTS=1`.

**왜 기본 OFF인가**: 기존 체크포인트들은 이 폰트들이 **Montserrat로 폴백된 이미지**로 학습됐다. 추론 시
렌더러가 이걸 다른 서체로 그리면 학습과 어긋난다. 영향 규모는 **test 62 / 2,375 디자인(153개 텍스트)**,
**train 196 / 19,095 디자인(463개 텍스트)**. 플래그 OFF 상태의 렌더러는 upstream 원본과 동작이 동일하다
(`git diff`가 순수 insertion).

### 5.2 `OPENCOLE_APPLY_OPACITY` — 요소 투명도

crello의 요소별 `opacity`를 렌더에 반영한다. 원래 렌더러는 이 값을 **아예 읽지 않아서** 반투명 장식이
solid로 그려졌다(실측: opacity를 전부 1.0으로 강제해도 픽셀 차이 **0**).

- 텍스트: `TextElement(..., opacity=example["opacity"][i])` → `render_text_fill`의 `Alphaf`가 동작
- 이미지/SVG: `drawImageRect(..., paint=skia.Paint(Alphaf=...))`
  (주의: `paint`는 **키워드**여야 한다 — 시그니처상 `options`가 먼저 온다)

**레이아웃 좌표에는 영향이 없고 픽셀만 바뀐다.** 켜면 `max_pixel_diff=86`으로 반영이 확인된다.

### 언제 켜나

| 상황 | 플래그 |
|---|---|
| 기존 체크포인트 추론/평가 (loose bbox, 구 json) | **끈다** (아무것도 안 붙임) |
| tight bbox 추출 · curation · ink overlap · 검수 시트 재현 | `OPENCOLE_EXTRA_FONTS=1` |
| crello 원본에 충실한 시각화/분석 | `OPENCOLE_EXTRA_FONTS=1 OPENCOLE_APPLY_OPACITY=1` |
| `train_curated.json`(tight)으로 학습한 모델을 추론 | 학습 때 쓴 설정 그대로 + **ink-anchor 렌더링** |

원칙은 하나다: **그 데이터/이미지를 만든 때와 같은 설정으로 렌더한다.**
`dataset/dataset/curation/` 의 산출물은 **`OPENCOLE_EXTRA_FONTS=1`, opacity는 OFF** 상태로 생성됐다
(opacity 플래그는 그 뒤에 추가됨).

```bash
# 추론 (기본 = 원본 동작)
CUDA_VISIBLE_DEVICES=5 python llava/infer/infer.py --data_path <old>.json ...

# curation 재현
OPENCOLE_EXTRA_FONTS=1 python dataset/src/crello/extract_tight_bbox.py ...
```

---

## 6. wrap-to-fit — `OPENCOLE_WRAP_TEXT` (**기본 ON**)

`renderer.py` 가 각 텍스트 요소를 **박스 너비에 맞춰 줄바꿈**한 뒤 그린다
(`auto_line.wrap_to_box`, 명시적 `\n` 은 보존하고 각 줄을 따로 감는다).

**왜 기본 ON 인가.** 초기엔 "데이터에 `\n` 을 baking" 하는 쪽을 택했지만 그건 **줄 수라는 레이아웃
정보를 정답에 굽는 것**이라 폐기했다. 큐레이션 데이터는 crello 원래 줄 구조를 그대로 두고 줄바꿈이
**박스에서 나오도록** 만들어졌다. 따라서 그 데이터로 학습한 모델은 **반드시 wrap 을 켜고 렌더해야**
하고, 끄면 글자가 다른 줄에 놓인다.

```bash
source setup_env.sh curated     # WRAP_TEXT=ON  + EXTRA_FONTS  (새 데이터용)
source setup_env.sh original    # WRAP_TEXT=off (큐레이션 이전 체크포인트용)
OPENCOLE_WRAP_TEXT=0 python ... # 일회성으로 끄기
```

빈 값(`export OPENCOLE_WRAP_TEXT=`)은 unset 과 같게 취급되어 ON 이다. 끄려면 `0/false/no/off`.

**요소별 예외**는 큐레이션 편집의 `nowrap` — crello 가 일부러 넘겨서 자르는 요소는 그대로 넘치게 둔다.
`build_final_boxes.py` 는 이 값을, 에디터가 안 건드린 요소는 `clip_review/decisions.tsv` 의 `keep` 을 본다.

> 별개로 `crello/util.py:render(..., auto_newline=False)` 라는 옛 경로가 있는데, 이건
> `auto_line.wrap_text_to_fit_box()` 를 쓰고 **첫 단어가 박스보다 넓을 때 빈 줄을 하나 만드는 버그**가
> 있다. 쓰지 말 것 — `wrap_to_box` 가 이걸 고친 구현이다.

---

## 7. 요약 체크리스트

- 텍스트가 박스보다 아래에서 시작한다 → 정상. `baseline = top + |ascent|` 때문. loose 박스 모델이면 일관되므로 그대로 두면 된다.
- tight 박스를 좌표로 예측/렌더한다 → **ink-anchor 필수**.
- 추론이 학습과 달라 보인다 → `OPENCOLE_EXTRA_FONTS` / `OPENCOLE_APPLY_OPACITY`가 켜져 있진 않은지 확인.
- tight bbox 픽셀이 미묘하게 크다 → JPEG 때문. `--lossless` 사용.
- 반투명 장식이 진하게 나온다 → 정상(기본 동작). 반영하려면 `OPENCOLE_APPLY_OPACITY=1` (§5.2).
- `Base model not found` / `HFValidationError` → 체크포인트 `adapter_config.json`의 base 경로가 사라진 것.
  `HF_HOME`을 설정하면 `infer.py`가 자동 복구하고, 아니면 `--model_base`로 직접 지정한다.

# 텍스트 박스 height 가 렌더된 글자를 못 덮는 문제

`*_curated_final.json` 의 텍스트 요소 **약 90%** 는 `height` 가 실제로 그려지는 글자보다 작다.
`592d203395a7a863ddcd9df1` 의 "GO" 와 "GREEN" 이 박스 아래로 삐져나오는 것이 그 예다.

`crello/fix_text_height.py` 가 이것을 고친다.

---

## 왜 이렇게 되어 있나

구조적인 문제다. `opencole/renderer/text_utils.py:render_text` 의 세로 배치는 이렇다.

```
line i 의 em-box top = i * font_size * line_height     (element 의 top 기준)
line i 의 baseline   = 그 값 - fAscent                  (fAscent 는 음수)
잉크 하단            = baseline + 글리프 bottom
```

즉 글자는 element `top` 에서 **아래로** 자라고, 총 세로 길이는 대략
`(n-1) * font_size * line_height + ascent + descent` 가 된다. `height` 는 이 값과 아무 관계 없이
들어가 있었다.

실측 (텍스트 요소 101개, 실제 렌더한 잉크 기준):

| height 규칙 | 덮는 비율 | 여유 중앙값 |
|---|---|---|
| 기존 json 값 | **10.9%** | −4.0px |
| `n * font_size * line_height` | 77.2% | +3.4px |
| `(n-1)*font_size*line_height + ascent + descent` | 92.1% | +5.3px |

폰트 메트릭 기반 규칙조차 8% 를 못 덮는다 — 글리프가 폰트가 선언한 ascent/descent 를 넘어가는
경우가 있기 때문이다. 그래서 **실제 잉크를 재는** 방식을 쓴다.

---

## height 를 바꿔도 안전한 이유 (그리고 안 되는 예외)

`text_utils.py` 는 `height` 를 **한 번도 읽지 않는다**. 텍스트 레이아웃의 입력이 아니다.

검증: 40개 디자인에서 모든 텍스트 요소의 height 에 +40px 하고 렌더를 비교했다.

```
angle == 0 텍스트만 +40 : 40/40 픽셀 동일
모든 텍스트 +40          : 33/40 동일, 7개 변함
```

**예외는 회전이다.** `renderer.py:139` 가 `canvas.rotate(angle, width/2, height/2)` 로 회전하므로
`angle != 0` 인 요소에서는 height 가 **위치 입력**이다. 위 표의 7개가 전부 회전 텍스트를 가진
디자인이었다.

기본값 `--rotated skip` 은 회전 요소를 건드리지 않는다(텍스트 요소의 약 7.8%).
`--rotated compensate` 는 피벗 이동량을 `left`/`top` 에서 상쇄해 100% 를 덮는다:

```
p ↦ (left, top) + R(p − c) + c,   c = (width/2, height/2)
c 가 c' 로 바뀌면 모든 점이 R(d) − d 만큼 밀린다 (d = c' − c)
⇒ left' = left + (R(d) − d)ₓ,  top' = top + (R(d) − d)_y
```

이 보정은 렌더를 정확히 보존한다(60/60 동일). 다만 좌표가 **소수**가 된다 — 정수로 반올림하면
0.5px 를 되돌려주게 되고 그것만으로 60개 중 5개의 렌더가 달라졌다. 파일의 다른 좌표는 전부
정수이므로, 이 불일치를 감수할 때만 쓴다.

---

## 잉크를 어떻게 재나

렌더하지 않는다. `make_text_blob` 이 각 span 을 `skia.Font(typeface, int(font_size))` 로 만들고
글리프 위치를 `getXPos` + `letterSpacing` 으로 잡으므로, `font.getBounds(glyphs)` 를 같은 위치로
옮기면 렌더될 잉크 사각형이 그대로 나온다.

실제 렌더 523개와 비교한 오차:

| edge | p05 | p50 | p95 | 최악 |
|---|---|---|---|---|
| left | −1.00 | 0.00 | 0.00 | −7.87 |
| top | −0.90 | 0.00 | +0.42 | −6.75 |
| right | −0.50 | 0.00 | +1.00 | +6.70 |
| **bottom** | **−0.43** | **+0.07** | **+0.93** | **−0.77** |

하단 오차가 −0.77px 이내이고 속도는 **28배** 빠르다. `--margin`(기본 2px)이 이 오차와
안티에일리어싱을 덮는다.

두 가지 함정:

- **줄은 `\n` 문자가 아니라 `lineMap` 이 정한다.** `make_text_spans` 가 `element.lineMap` 으로
  줄을 자르므로 lineMap 을 안 만들면 여러 줄이 한 줄로 합쳐져 측정된다.
- **wrap 을 먼저 걸어야 한다.** `renderer.py` 가 `WRAP_TEXT` 일 때 박스 폭에 맞춰 다시 줄바꿈한
  뒤 TextElement 를 만든다. 원문 그대로 재면 3줄짜리를 1줄로 재게 된다.
- 그래서 **데이터가 렌더된 것과 같은 플래그로 실행해야 한다**:
  `OPENCOLE_WRAP_TEXT=1 OPENCOLE_EXTRA_FONTS=1`.

---

## 실행

```bash
cd /home/cvlab19/project/jaeho/elem2design
OPENCOLE_WRAP_TEXT=1 OPENCOLE_EXTRA_FONTS=1 \
  python dataset/src/crello/fix_text_height.py \
    --in  dataset/dataset/json/train_curated_final.json \
    --out dataset/dataset/json/train_curated_final_h.json
```

플래그: `--margin`(2) `--shrink`(기본은 키우기만 한다) `--rotated skip|compensate` `--limit`.

## 결과

| 파일 | 텍스트 요소 | 부족했던 것 | 키운 것 | 중앙값 | p95 | 최대 |
|---|---|---|---|---|---|---|
| `test_curated_final.json` | 9,364 | 8,419 (89.9%) | 8,419 | +8px | +33px | +567px |
| `train_curated_final.json` | 72,371 | 65,897 (91.1%) | 65,897 | +7px | +31px | +469px |
| `predictor_train_IG_order_pixel_sorted.json` | 72,371 | 65,897 (91.1%) | 65,897 | +7px | +31px | +469px |

출력은 원본 옆에 `_h` 를 붙여 쓴다. 회전 요소는 세 파일 모두 5,123개(train)/728개(test)를 건너뛴다.

### curated 와 predictor 를 따로 고쳐도 되나 — 된다

predictor 학습 데이터는 curated 에서 파생된 것이라 "curated 를 고치고 다시 뽑아야 하나" 싶지만,
**두 파일의 박스는 애초에 같다**: `left/top/width/height` 가 182,263개 요소 전부 일치했다.
따로 고친 결과도 182,262/182,263 이 일치한다.

유일한 차이 1건은 이 도구 때문이 아니라 **두 원본의 `font_size` 가 다르기 때문**이다
(`5928030c95a7a863ddcd8fb0` el 7: curated `11.5` vs predictor `13` — curated 전체에서 비정수
font_size 는 이것 하나뿐이다). 폰트가 크면 같은 폭에서 줄이 더 늘어나 박스가 더 높아야 한다
(42 vs 77). 각 파일이 **자기 font_size 기준으로** 맞게 계산된 것이므로, 이 쪽이 curated 의 height 를
그대로 복사하는 것보다 옳다.

검증 (60개 디자인):

```
렌더 동일        60/60
잉크를 덮는 비율  12.4% → 96.0%   (--rotated skip)
                12.4% → 100.0%  (--rotated compensate)
남은 미달        회전 요소뿐
여유             최소 +2.0, 중앙값 +2.5, p95 +3.0
```

바뀐 필드가 `height` 뿐인 것도 확인했다 (test 28,706개 요소 중 8,419개 변경,
`fields touched {'height': 8419}`, 줄어든 것 0).

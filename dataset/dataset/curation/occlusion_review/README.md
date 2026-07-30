# 이미지에 가려진 텍스트 검수

`ele_<n>.png` 의 `n` 이 **그리는 순서**라서, 어떤 요소가 텍스트를 덮으려면 인덱스가 **더 커야** 한다.
그런데 인덱스 순서 + 박스 교차만으로는 못 잡는다 — 텍스트 위에 오는 요소는 대부분 투명 영역이 넓은
svg/png 장식이라, 박스는 겹치지만 글자는 한 픽셀도 안 가려지는 경우가 훨씬 많다.

그래서 **잉크 가시성**으로 쟀다 (파이프라인 전체에서 쓰는 색 반전 트릭):

| | 뜻 |
|---|---|
| `total` | 텍스트 요소를 **혼자** 그렸을 때 글자가 닿는 모든 픽셀 |
| `visible` | 텍스트 + (그 잉크에 실제로 닿는, 인덱스가 더 큰 비텍스트 요소들) 을 그렸을 때 살아남는 픽셀 |
| `hidden` | `1 - visible / total` |
| `dimmed` | 살아는 있지만 변화량이 절반 미만 — 반투명 오버레이에 **덮인** 경우 |

텍스트 요소의 색만 바꿔 두 번 렌더하므로 두 렌더는 글자가 닿는 자리에서만 다르다. 반투명 오버레이는
변화가 그대로 통과하므로 `hidden` 에 안 들어간다(그게 의도다) — `dimmed` 로 따로 센다.

박스 prefilter 를 여기서는 써도 된다: 이미지는 자기 rect 밖으로 안 나가므로(텍스트와 달리) 회전을
반영한 AABB 가 정확한 상한이다.

## 결과

전수 스캔 → **618개 텍스트 요소 / 485개 디자인** (`text_occlusion_{train,test}.jsonl`).

| 가려짐 | 개수 | | 가리는 요소 | 개수 |
|---|---|---|---|---|
| ≥ 90% | 34 | | svgElement | 547 |
| 50–90% | 20 | | imageElement | 111 |
| 20–50% | 93 | | maskElement | 66 |
| 5–20% | 270 | | | |
| < 5% | 201 | | | |

시트는 `hidden` 또는 `dimmed` 가 **5% 이상**인 428개만, 심한 것부터 담았다 (86장, 장당 5행).

## 시트 읽는 법

행마다 텍스트 잉크 기준으로 자른 세 패널:

| 패널 | 내용 |
|---|---|
| **PREVIEW** | crello 자신의 렌더 (흰 배경 합성 — `wrap_oracle.preview_rgb`) |
| **CURRENT** | 우리가 렌더한 것 = `crello_images_revised/<id>/layer_4.png` |
| **TEXT ONLY** | 텍스트 요소만. **빨강 = 캔버스에 못 닿는 잉크** |

판단 기준은 **PREVIEW** 다:

- PREVIEW 에서도 안 보이면 → crello 도 가린다. **디자인 의도**이므로 그대로 둔다(`keep`).
- PREVIEW 에서는 보이는데 CURRENT 에서 가려지면 → 우리 쪽 그리기 순서/기하가 틀렸다(`fix`).

## 판정 입력

`decisions.tsv` 의 첫 열 `decision` 을 채운다 (`keep` / `fix` / `unsure`). 행 순서는 시트와 같고
`sheet`·`row` 열로 대조하면 된다.

```
decision  sheet  row  split  id  elem  crello  hidden  dimmed  occluders  text
```

## 재생성

```bash
source setup_env.sh curation
python dataset/src/crello/find_text_occlusion.py \
    --json dataset/dataset/json/train_curated_final.json --split train \
    --out dataset/dataset/curation/text_occlusion_train.jsonl        # test 도 같이
python dataset/src/crello/make_occlusion_sheet.py \
    --occlusion dataset/dataset/curation/text_occlusion_{train,test}.jsonl \
    --min-hidden 0.05 --out dataset/dataset/curation/occlusion_review
```

기하와 텍스트를 `_curated_final.json` 에서 읽으므로 **최종 박스가 바뀌면 다시 돌려야 한다.**
전수 스캔은 8샤드로 약 1시간이다 (`--start/--stop`).

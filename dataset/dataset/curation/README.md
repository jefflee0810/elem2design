# crello curation 파이프라인

목표: crello 원본 어노테이션을 **텍스트가 제대로 배치되고 bbox가 잉크에 딱 맞는** 학습 데이터로 다듬는다.
대상은 **text ↔ text 문제만** — 텍스트가 이미지/배경 위에 놓이는 건 정상 디자인이라 손대지 않는다.

> **적용한 규칙(무엇을 정답으로 보았는가) → [`CURATION_RULES.md`](../../../CURATION_RULES.md).**
> 이 문서는 실행 순서와 산출물 현황을 다룬다.

> 실행 전 반드시 `source setup_env.sh curation` (폰트 매핑 플래그가 켜져야 재현됨 → [`RENDERER.md`](../../../RENDERER.md))

```
train.json / test.json
  │
  ├─1) 빈 줄 정규화        normalize_newlines.py      → *_newline_normalized_v2.json
  │      preview 오라클로 "\n\n" 접기 (crello는 빈 줄을 거의 안 띄움)
  │
  ├─2) 잘림/넘침 수정      find_overflow_candidates.py → clip_review/  (사람 검수)
  │                        apply_clip_decisions.py     → *_clipfixed.json
  │      crello는 wrap 하지 않고 박스에서 자른다 → \n 을 넣어 다 보이게 (GT = 수정본)
  │
  ├─3) 잉크 패스           compute_ink_pass.py         → ink_pass_*.jsonl
  │      요소당 흑/백 2회 렌더 → tight bbox + 전쌍 잉크 겹침 (박스 prefilter 없음)
  │      classify_overlaps.py → overlap_classified_*.jsonl  (shadow/translucent/decorative/faint/manual)
  │
  ├─4) 수동 수정          serve_curation_editor.py    → curation_edits.jsonl
  │      한 화면에서 text(\n) / font / font_size / 위치를 고치고 서버가 즉시 재렌더
  │      대상: clip_review 에서 keep 한 것(폰트로 고쳐야 함) + 겹침 manual
  │                        apply_curation_edits.py     → *_edited.json   (text·font·size 반영)
  │
  ├─5) 편집 반영          apply_curation_edits.py     → *_edited.json (text·font·size)
  │
  ├─6) 최종 박스          build_final_boxes.py        → final_boxes_*.jsonl
  │      요소별 wrap/overflow 정책으로 렌더 → 잉크로 폭·높이 산출 → 정렬·회전 보정
  │                        apply_final_boxes.py        → *_curated_final.json
  │
  └─7) 이미지 재생성      render_revised_images.py    → crello_images_revised/<id>/layer_4.png
                              (json 의 order 대로 재적층, 이동한 이미지 요소 반영)
```

## 현재 상태

| 단계 | 산출물 | 규모 | 상태 |
|---|---|---|---|
| 1 | `{train,test}_newline_normalized_v2.json` | train 5,401 / test 769 디자인 변경 | ✅ |
| 2 | `{train,test}_clipfixed.json` | 1,626개 텍스트 수정 (1,306 디자인) | ✅ |
| 3 | `ink_pass_{train,test}.jsonl` | 텍스트 81,734개, 겹침 2,252쌍 | ✅ |
| 4 | `curation_edits.jsonl` | **1,480 편집 / 1,030 디자인** (nowrap 638, dy 428, dx 285, text 152, font_size 143, order 129, font 41) | ✅ |
| 5 | `{train,test}_edited.json` | text 152 · font 41 · font_size 142 · **order 전 요소** · 이미지 이동 96 | ✅ |
| 6 | `{train,test}_curated_final.json` | 박스 81,690개 적용 (train 72,334 / test 9,356) | ✅ |
| 7 | **`/data2/jaeho/crello_images_revised`** | layer_4.png **20,532장** (7.8 GB) | ✅ |

> ⚠ 7번 위치가 바뀌었다. `/data` 가 100% 찼고 (`/data2/jaeho/layout` 은 `/data/jaeho/layout` 으로 가는
> **심볼릭 링크**라 같은 디스크다) 실제 `/data2` 경로로 옮겼다. `ele_*.png` 는 여전히
> `/data/jaeho/layout/crello_images` 에 있고 재생성 대상이 아니다.

### 최종 박스 품질

| | train | test |
|---|---|---|
| 위치 복원 성공 | 99.95% | 99.99% |
| 줄 수 보존 | **100.00%** (0/71,738) | **100.00%** (0/9,291) |
| 폭 비율(새/기존) 중앙값 | 0.897 | 0.895 |
| order 순열 정상 | 18,157 / 18,157 | 2,375 / 2,375 |
| 축소 / 유지 / 확대 | 82 / 15 / 2 % | 81 / 16 / 3 % |

높이 중앙값 0.797. 렌더 20,532장 전수 검사: 손상 0, 캔버스 크기 불일치 0, json 대비 누락 0.
재적층(order 변경) 92 디자인, 이미지 이동 96 요소.

### 검수 후 재생성 순서 (반드시 이 순서로)

`curation_edits.jsonl` 은 에디터가 계속 갱신한다. `_edited.json` 은 그 스냅샷이므로 **편집이 끝날
때마다 1번부터 다시** 돌려야 한다. 한 번 건너뛰어서 text 편집 9건이 최종 json 까지 못 갔고,
"에디터에서는 맞는데 이미지가 다르다" 는 증상으로 나타났다.

```bash
source setup_env.sh curation
# 1 편집 → json  (text·font·font_size. dx/dy 는 여기 쓰지 않는다)
python dataset/src/crello/apply_curation_edits.py --edits .../curation_edits.jsonl \
    --json-dir dataset/dataset/json --in-suffix _newline_normalized_v2 --out-suffix _edited
# 2 검수 큐 갱신 (에디터가 읽는다)
python dataset/src/crello/find_suspect_breaks.py --out .../suspect_breaks.jsonl
# 3 박스  ← --decisions 를 빠뜨리면 clip `keep` 이 wrap 되어 버린다
python dataset/src/crello/build_final_boxes.py --json dataset/dataset/json/<split>_edited.json \
    --split <split> --edits .../curation_edits.jsonl --decisions .../clip_review/decisions.tsv \
    --out .../final_boxes_<split>.jsonl
# 4 최종 json → 5 이미지
python dataset/src/crello/apply_final_boxes.py ...
python dataset/src/crello/render_revised_images.py ... --overwrite --only-ids <바뀐 id>
```

`--only-ids` 로 부분 재계산할 때는 **바뀐 디자인 집합을 정확히** 잡아야 한다
(`_edited.json` 을 이전 판과 diff 하는 게 가장 안전하다).

### 폭 탐색 (`choose_width`) — 네 번 틀린 자리

줄 수 보존은 처음 94.9%(train)에서 시작해 네 번의 수정을 거쳐 100%가 됐다. 모두 "폭을 재서
쓰면 된다"는 가정이 깨진 경우로, **반드시 `wrap_to_box` 로 검증**해야 한다.

1. **폰트/크기 출처** — 박스는 `int(46.784)=46`, json·렌더러는 `47`. 크롤로 원본이 아니라
   **json 주석의 font·font_size** 를 써야 한다. (train 5.07% → 0.179%)
2. **음수 letter-spacing** — 줄 전체를 재면 래퍼가 단어별로 누적하는 폭보다 좁게 나와 줄이 쪼개진다.
   측정값은 출발점일 뿐, 위로 탐색해 검증해야 한다.
3. **탐색 방향** — 측정값이 안 맞을 때 **줄이 쪼개졌는지 합쳐졌는지**로 방향이 갈린다.
   - 쪼개짐(측정 과소): 위로 탐색해 **가장 작은** 유효 폭. `lines` 는 원래 박스 폭 `box_w` 에서
     나왔으므로 `box_w` 가 **하드 천장**이다 — 천장 없이 올라가면 창을 넘어 줄이 합쳐진다.
   - 합쳐짐(측정 과대): 아래로 탐색해 **가장 큰** 유효 폭. ⚠ 여기서 *가장 작은* 것을 찾으면
     **폭이 1 px 로 붕괴**한다. `"Let’s escape toNeverland"` 처럼 끊을 수 없는 토큰뿐인 텍스트는
     아무리 좁혀도 토큰당 한 줄이라 줄 수가 그대로여서 `ok` 가 0 까지 성립한다. (실제로 8개 요소가
     폭 1 로 저장됐다 — 줄 수 검증은 통과하므로 **폭 분포를 따로 봐야 잡힌다**.)
4. **정수 반올림 방향** — 유효 구간이 1 px 보다 좁을 수 있다(실측 `[155.0, 157.5]`, `[82.0, 82.9]`).
   올림하면 구간을 벗어난다. `floor(target)` 부터 `floor(base)` 까지 **정수를 내려가며** 검증할 것
   (`base` 는 이분탐색 상한이라 정수보다 미세하게 크므로 하한에 `ceil` 을 쓰면 정답을 건너뛴다).

## 겹침 분류 (2,252쌍)

| 카테고리 | train | test | 처리 |
|---|---|---|---|
| **manual** | 221 | 31 | 사람이 옮긴다 → `bbox_editor/` |
| shadow | 716 | 84 | 🛡 보호 (의도적 그림자/에코) |
| translucent | 104 | 15 | 🛡 보호 (한쪽 opacity < 0.9) |
| decorative | 255 | 29 | 대개 의도적 (크기비 ≥2.5 레이어드 타이포) |
| faint | 704 | 93 | 무시 (`ink_iou` < 0.02) |

## 검수 자료

| 폴더 | 내용 |
|---|---|
| `clip_review/` | 잘림/넘침 254장 시트 + `decisions.tsv` (완료) |
| `overlap_review/` | manual 겹침 32장 시트 (2패널) |
| **`overlap_review_all/`** | **전 카테고리 282장 시트 (3패널: PREVIEW │ CURRENT │ POSTER 전체)** |
| **`serve_curation_editor.py`** | **대화형 에디터 (서버) — text/font/size/위치를 고치면 즉시 재렌더. `--port 8601`** |
| `bbox_editor/` | 정적 드래그 전용 에디터 11개 html (이동만 가능, 참고용) |

## 알아둘 것

- **crello는 word-wrap 하지 않는다** — 박스에서 자른다. 이전의 "wrap 한다" 결론은 반증됐다
  ([`TEXT_CLIPPING.md`](../../../TEXT_CLIPPING.md), [`word_wrap_analysis.md`](word_wrap_analysis.md))
- **preview는 RGBA이고 배경이 투명** — `.convert("RGB")` 하면 화면의 40~70%가 검정이 되어 모든 오라클이
  망가진다. 반드시 `wrap_oracle.preview_rgb()` (흰 배경 합성)를 쓸 것
- **그림자 판정의 w/h 비교는 tight 박스로** — 원본 crello 박스는 제각각 헐렁해서 그걸 쓰면 그림자 쌍이
  전부 조건을 놓친다
- **박스를 옮기면 잉크도 정확히 같이 평행이동**한다 (회전 pivot이 박스 중심) → 이동 후 tight bbox는
  재렌더 없이 `+ (dx, dy)`
- 겹침 탐지에 **박스 prefilter를 쓰면 안 된다** — 글자는 회전·ascent offset·넘침으로 박스 밖에 자주 놓인다
- **텍스트의 dx/dy 는 json 에 쓰지 않는다** — `build_final_boxes.py --edits` 가 재측정할 때 반영하므로
  json 에도 쓰면 이중 적용된다. **비텍스트 요소는 반대** — 잉크 패스가 없고 박스가 곧 rect 라
  `apply_curation_edits.py` 가 `left/top` 에 직접 더한다
- **`order` 는 `ele_<n>.png` 의 `n`**(= crello 인덱스, 그리는 순서). 편집하면 순열이므로 나머지가
  밀린다(remove-and-reinsert). json 에는 **모든 요소**에 절대 위치로 쓰고, **파일명은 안 바꾼다**
- 폰트는 crello 의 ClassLabel 262종 중에서만 고를 수 있다(261종 실제 보유). 임의의 opencole 폰트는 불가

### 검증해서 기각한 가설

| 가설 | 검증 | 결과 |
|---|---|---|
| crello가 박스 너비로 word-wrap 한다 | 후보 1,657개 전수 판정 | ✗ `CLIPPED 1,482 / WRAP 58`(대부분 가짜) |
| 겹침이 대체 폰트가 넓어서 생긴다 | manual 252쌍 폰트 확인 | ✗ 대체 폰트 0% |
| crello가 박스 안에서 세로 중앙정렬 한다 | 여유 있는 요소 120개 top vs center 판정 | ✗ `TOP 119 / CENTER 1` |

[`overlap_analysis.md`](overlap_analysis.md)는 **구버전**(박스 prefilter + 깨진 preview 기준)이라 참고만.

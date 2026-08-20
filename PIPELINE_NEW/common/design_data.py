"""Everything the three agents need about one design, assembled from the on-disk sources.

The one thing to be careful about is the asset path. An element's index is NOT its `ele_*.png`
number -- `ele_N` is crello's raw draw order, the index is the position in the curated element list.
For design 592d203395a7a863ddcd9df1 element 0 is `ele_1.png` and element 5 is `ele_13.png`. The
mapping lives in `render_image`, and using `ele_{index}.png` instead would feed the predictor the
wrong pictures and render the wrong bitmaps. Verified against the training image lists on 200/200
designs.

An element is an image element iff `render_text[i] == ""` -- that is the rule the data pipeline used,
and reconstructing the training `image` arrays with it succeeds 200/200.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

CURATED_DIR = "/home/cvlab19/project/junhwan/POSTERGEN/DATA_GENERATION_PIPELINE/data"
REFERENCE_DIR = "/home/cvlab19/project/junhwan/POSTERGEN/data"

# `title` and `intention` come from the opencole metadata, NOT from crello. crello's own `title`
# is a different string ("Citation about green planet" where the planner was trained on
# "Go Green | We can help you"). This file covers test 2375/2375 and train 18155/18157.
METADATA_JSON = "/home/cvlab19/project/junhwan/POSTERGEN/artifacts/viewer/design_metadata.json"

ELEMENT_ROOT = "/data/jaeho/layout/crello_images"
REFERENCE_ROOT = "/data2/jaeho/crello_images_revised"

_CANVAS_W = re.compile(r"width:?\s*(\d+)\s*px", re.IGNORECASE)
_CANVAS_H = re.compile(r"height:?\s*(\d+)\s*px", re.IGNORECASE)

NOT_PROVIDED = "Not provided."


@dataclass
class DesignRecord:
    design_id: str
    split: str
    canvas_width: int
    canvas_height: int
    render_image: list[str]
    render_text: list[str]
    title: str
    intention: str
    intention_source: str
    reference_ids: list[str]
    reference_paths: list[str] = field(default_factory=list)

    @property
    def element_ids(self) -> list[int]:
        return list(range(len(self.render_text)))

    @property
    def image_element_ids(self) -> list[int]:
        return [i for i, t in enumerate(self.render_text) if t == ""]

    def is_image(self, i: int) -> bool:
        return self.render_text[i] == ""

    def asset_path(self, i: int) -> str:
        return os.path.join(ELEMENT_ROOT, self.render_image[i])

    def meta(self) -> dict:
        return {
            "design_id": self.design_id,
            "split": self.split,
            "canvas": [self.canvas_width, self.canvas_height],
            "n_elements": len(self.render_text),
            "image_element_ids": self.image_element_ids,
            "render_text": self.render_text,
            "asset_paths": [self.asset_path(i) for i in self.element_ids],
            "title": self.title,
            "intention": self.intention,
            "intention_source": self.intention_source,
            "reference_ids": self.reference_ids,
            "reference_paths": self.reference_paths,
        }


def _canvas_from_conversation(entry: dict) -> tuple[int, int]:
    v = entry["conversations"][0]["value"]
    w, h = _CANVAS_W.search(v), _CANVAS_H.search(v)
    if not (w and h):
        raise ValueError(f"canvas size not found for {entry.get('id')}")
    return int(w.group(1)), int(h.group(1))


_META_CACHE: dict | None = None


def _load_metadata() -> dict:
    global _META_CACHE
    if _META_CACHE is None:
        with open(METADATA_JSON, encoding="utf-8") as fh:
            _META_CACHE = json.load(fh)["records"]
    return _META_CACHE


def references_from_predictor_json(path: str) -> dict[str, list[str]]:
    """{design_id: [reference design ids]} out of a predictor-format json.

    The retrieval ablations ship as predictor training files rather than `reference_inf`: the
    references sit in the `image` list as `.../<reference design id>/gt.png`, between the element
    assets and the group assets. Only the IDS are taken -- the pictures are then loaded from
    REFERENCE_ROOT exactly as the default set is, so an ablation changes WHICH references are shown
    and nothing about how they are rendered.
    """
    out: dict[str, list[str]] = {}
    for entry in json.load(open(path)):
        did = entry["id"].split("__")[0]
        ids = [x.rsplit("/", 2)[-2] for x in entry.get("image", []) if x.endswith("/gt.png")]
        if ids:
            out[did] = ids
    return out


def _curated_path(split: str) -> str:
    """The curated file, whichever of the two names is on disk.

    The height-fixed rebuild replaced `<split>_curated_final.json` with `..._final_h.json` in
    POSTERGEN's data directory. Only the conversation text differs -- the id, canvas size,
    `render_image` and `render_text` this function's caller reads are identical across all 2375
    test designs (verified), so either file gives the same records and a run does not become
    incomparable by picking the other one.
    """
    for name in (f"{split}_curated_final.json", f"{split}_curated_final_h.json"):
        p = os.path.join(CURATED_DIR, name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        f"no {split}_curated_final[_h].json in {CURATED_DIR}")


def load_records(
    split: str,
    ids: list[str] | None = None,
    *,
    intention_map: dict[str, str] | None = None,
    reference_json: str | None = None,
) -> dict[str, DesignRecord]:
    curated = json.load(open(_curated_path(split)))
    refs = {
        r["design_id"]: r["references"]
        for r in json.load(open(os.path.join(REFERENCE_DIR, split, f"reference_inf_{split}.json")))
    }
    reference_fallbacks: list[str] = []
    if reference_json:
        # A design the override does not cover keeps its DEFAULT references rather than losing
        # them. The ablation files are not always complete -- the aspect-ratio-filtered one has
        # 2357 of the split's 2375, presumably because no candidate cleared the threshold -- so
        # those designs are not part of the ablation and the run records which they were.
        override = references_from_predictor_json(reference_json)
        refs = {**refs, **override}
        print(f"[refs] {reference_json}\n[refs] {len(override)} designs overridden")
    meta = _load_metadata()
    overrides = dict(intention_map or {})

    wanted = set(ids) if ids else None
    out: dict[str, DesignRecord] = {}
    for entry in curated:
        did = entry["id"].split("__")[0]
        if wanted is not None and did not in wanted:
            continue
        if reference_json and did not in override:
            reference_fallbacks.append(did)
        w, h = _canvas_from_conversation(entry)
        m = meta.get(did) or {}
        titles = {did: m.get("title") or ""}
        if did in overrides:
            intention, source = overrides[did], "map"
        elif m.get("intention"):
            intention, source = m["intention"], "design_metadata"
        else:
            intention, source = NOT_PROVIDED, "default"
        rec = DesignRecord(
            design_id=did,
            split=split,
            canvas_width=w,
            canvas_height=h,
            render_image=list(entry["render_image"]),
            render_text=list(entry["render_text"]),
            title=titles.get(did, ""),
            intention=intention,
            intention_source=source,
            reference_ids=list(refs.get(did, [])),
        )
        rec.reference_paths = [
            os.path.join(REFERENCE_ROOT, r, "layer_4.png") for r in rec.reference_ids
        ]
        out[did] = rec
    if wanted:
        for did in wanted - set(out):
            print(f"[design_data] {did} not in {split}_curated_final.json")
    if reference_fallbacks:
        print(f"[refs] {len(reference_fallbacks)} design(s) not in that file, "
              f"kept their default references: {reference_fallbacks[:5]}"
              f"{' ...' if len(reference_fallbacks) > 5 else ''}")
    load_records.last_reference_fallbacks = list(reference_fallbacks)
    return out


def missing_assets(rec: DesignRecord) -> list[str]:
    paths = [rec.asset_path(i) for i in rec.image_element_ids] + rec.reference_paths
    return [p for p in paths if not os.path.exists(p)]

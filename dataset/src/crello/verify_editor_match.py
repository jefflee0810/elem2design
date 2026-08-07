"""Does the final render reproduce what the reviewer approved in the editor?

The curated boxes are supposed to be a re-description of the editor's render: same glyphs, same
place. `build_final_boxes.py` only checks that the ink BBOX lands where it did, which is weaker --
a box can restore the bbox and still lay the text out differently inside it.

This renders both sides at the SAME (full canvas) size and compares pixels:

    EDITOR   crello geometry + the reviewer's edits, wrapped the way serve_curation_editor wraps
             (per-element `nowrap` honoured, crello box width)
    FINAL    the curated json, wrapped at the curated box width -- what render_revised_images makes

Both are drawn with the renderer's own wrapping OFF and the text pre-wrapped here, so the comparison
is not at the mercy of a global flag.

Usage:
    source setup_env.sh curation
    python dataset/src/crello/verify_editor_match.py --split train --limit 300 \
        --out dataset/dataset/curation/editor_match_train.jsonl
"""
import argparse
import io
import json
import os
import re

os.environ["OPENCOLE_WRAP_TEXT"] = "0"          # both sides pre-wrap; must precede the import

import numpy as np                                                       # noqa: E402
from PIL import Image                                                    # noqa: E402
from tqdm import tqdm                                                    # noqa: E402

from layoutlib.hfds import hfds_factory, hfds_helper_factory             # noqa: E402
from opencole.renderer.renderer import ExampleRenderer                   # noqa: E402
from opencole.renderer.auto_line import wrap_to_box                      # noqa: E402

_ELE_IMG = re.compile(r"ele_(\d+)\.png")
GPT_ELE = re.compile(r'\{[^{}]*?"index"[^{}]*?\}')
CANVAS_RE = re.compile(r"canvas width (\d+)px, canvas height (\d+)px")
THR = 25


def crello_index_map(entry):
    return {i: int(m.group(1)) for i, p in enumerate(entry.get("render_image", []))
            if (m := _ELE_IMG.search(p))}


def gpt_elements(entry):
    out = {}
    for turn in entry["conversations"]:
        if turn["from"] != "gpt":
            continue
        for m in GPT_ELE.findall(turn["value"]):
            try:
                o = json.loads(m)
            except Exception:
                continue
            if "index" in o:
                out[o["index"]] = o
    return out


def canvas_size(first_human):
    m = CANVAS_RE.search(first_human)
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)


def resolve_order(n, targets):
    seq = list(range(n))
    for ci in sorted(targets):
        if ci in seq:
            seq.remove(ci)
            seq.insert(max(0, min(len(seq), targets[ci])), ci)
    return seq


def permute(ex, seq):
    n = ex["length"]
    return {k: ([v[i] for i in seq] if isinstance(v, list) and len(v) == n else v)
            for k, v in ex.items()}


def render(ex, helper, renderer, ms):
    b = renderer.render(example=helper.convert_for_renderer(ex), max_size=ms)
    return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", required=True, choices=["train", "test"])
    p.add_argument("--base-suffix", default="_newline_normalized_v2", help="pristine json the editor shows")
    p.add_argument("--final-suffix", default="_curated_final")
    p.add_argument("--edits", default="dataset/dataset/curation/curation_edits.jsonl")
    p.add_argument("--decisions", default="dataset/dataset/curation/clip_review/decisions.tsv")
    p.add_argument("--json-dir", default="dataset/dataset/json")
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--start", type=int, default=0)
    args = p.parse_args()

    import csv
    edits = {}
    for line in open(args.edits):
        if line.strip():
            r = json.loads(line)
            if r["split"] == args.split:
                edits[(r["id"], int(r["elem"]))] = r
    keep = set()
    if os.path.exists(args.decisions):
        for r in csv.DictReader(open(args.decisions, newline=""), delimiter="\t"):
            if (r.get("decision") or "").strip().lower() == "keep" and r["split"] == args.split:
                keep.add((r["id"], int(r["elem"])))

    dd = hfds_factory("crello")
    helper = hfds_helper_factory("crello", features=dd[args.split].features)
    renderer = ExampleRenderer(features=helper.renderer_features)
    fam_feat = helper.features["font"].feature
    type_feat = helper.features["type"].feature
    text_name = helper.text_element_type_name
    id2idx = {x: i for i, x in enumerate(dd[args.split]["id"])}

    base = {e["id"].split("__")[0]: e
            for e in json.load(open(f"{args.json_dir}/{args.split}{args.base_suffix}.json"))}
    final = json.load(open(f"{args.json_dir}/{args.split}{args.final_suffix}.json"))
    final = final[args.start:]
    if args.limit:
        final = final[:args.limit]

    n_same = n_diff = n_skip = 0
    with open(args.out, "w") as fout:
        for fe in tqdm(final, desc=args.split):
            did = fe["id"].split("__")[0]
            be = base.get(did)
            if be is None or did not in id2idx:
                n_skip += 1
                continue
            W, H = canvas_size(fe["conversations"][0]["value"])
            if W is None:
                n_skip += 1
                continue
            ex0 = dd[args.split][id2idx[did]]
            ms = max(W, H)
            cm = crello_index_map(fe)
            bann, fann = gpt_elements(be), gpt_elements(fe)
            kinds = [type_feat.int2str(t) if isinstance(t, int) else t for t in ex0["type"]]

            # ---- EDITOR side: crello geometry + edits, wrapped as the editor wraps
            e_text = list(ex0["text"])
            e_left, e_top = list(ex0["left"]), list(ex0["top"])
            e_font, e_size = list(ex0["font"]), list(ex0["font_size"])
            for i, ci in cm.items():
                if ci >= ex0["length"]:
                    continue
                o = bann.get(i) or {}
                if o.get("font_size") is not None:
                    e_size[ci] = float(int(o["font_size"]))          # the editor draws the annotation's size
                if i < len(be.get("render_text", [])):
                    e_text[ci] = be["render_text"][i]
                r = edits.get((did, i)) or {}
                if r.get("text") is not None:
                    e_text[ci] = r["text"]
                if r.get("font"):
                    try:
                        e_font[ci] = fam_feat.str2int(r["font"])
                    except Exception:
                        pass
                if r.get("font_size"):
                    e_size[ci] = float(int(float(r["font_size"])))
                e_left[ci] += float(r.get("dx") or 0) / W
                e_top[ci] += float(r.get("dy") or 0) / H
            for i, ci in cm.items():
                if ci >= ex0["length"] or kinds[ci] != text_name or not (e_text[ci] or "").strip():
                    continue
                k = (did, i)
                wrapping = (not (edits.get(k) or {}).get("nowrap")) if k in edits else (k not in keep)
                if not wrapping:
                    continue
                fam = fam_feat.int2str(e_font[ci]) if isinstance(e_font[ci], int) else str(e_font[ci])
                e_text[ci] = wrap_to_box(e_text[ci], ex0["width"][ci] * W, fam, int(e_size[ci]),
                                         ex0["letter_spacing"][ci], bool(ex0["capitalize"][ci]))
            ed = dict(ex0)
            ed.update(text=e_text, left=e_left, top=e_top, font=e_font, font_size=e_size)

            # ---- FINAL side: the curated json, wrapped at the curated width
            f_text = list(ex0["text"])
            f_left, f_top = list(ex0["left"]), list(ex0["top"])
            f_w, f_h = list(ex0["width"]), list(ex0["height"])
            f_font, f_size = list(ex0["font"]), list(ex0["font_size"])
            for i, ci in cm.items():
                if ci >= ex0["length"]:
                    continue
                o = fann.get(i)
                if kinds[ci] != text_name:
                    if o and "left" in o and (o["left"] != round(ex0["left"][ci] * W)
                                              or o["top"] != round(ex0["top"][ci] * H)):
                        f_left[ci], f_top[ci] = o["left"] / W, o["top"] / H
                    continue
                if i < len(fe.get("render_text", [])):
                    f_text[ci] = fe["render_text"][i]
                if not o:
                    continue
                f_left[ci], f_top[ci] = o["left"] / W, o["top"] / H
                f_w[ci], f_h[ci] = o["width"] / W, o["height"] / H
                if o.get("font"):
                    try:
                        f_font[ci] = fam_feat.str2int(o["font"])
                    except Exception:
                        pass
                if o.get("font_size"):
                    f_size[ci] = float(int(o["font_size"]))
                fam = o["font"]
                if (f_text[ci] or "").strip():
                    f_text[ci] = wrap_to_box(f_text[ci], o["width"], fam, int(o["font_size"]),
                                             ex0["letter_spacing"][ci], bool(ex0["capitalize"][ci]))
            fx = dict(ex0)
            fx.update(text=f_text, left=f_left, top=f_top, width=f_w, height=f_h,
                      font=f_font, font_size=f_size)

            # ---- stacking: both sides follow the annotation
            tg = {cm[i]: int(r["order"]) for i, r in
                  ((i, edits.get((did, i)) or {}) for i in cm) if r.get("order") is not None}
            seq = resolve_order(ex0["length"], tg)
            if seq != list(range(ex0["length"])):
                ed, fx = permute(ed, seq), permute(fx, seq)

            a, b = render(ed, helper, renderer, ms), render(fx, helper, renderer, ms)
            hh, ww = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
            d = np.abs(a[:hh, :ww].astype(int) - b[:hh, :ww].astype(int)).max(-1)
            n = int((d > THR).sum())
            if n == 0:
                n_same += 1
            else:
                n_diff += 1
                ys, xs = np.where(d > THR)
                fout.write(json.dumps({"split": args.split, "id": did, "px": n,
                                       "frac": round(n / (hh * ww), 6),
                                       "bbox": [int(xs.min()), int(ys.min()),
                                                int(xs.max()) + 1, int(ys.max()) + 1]}) + "\n")
                fout.flush()
    tot = n_same + n_diff
    print(f"일치 {n_same}/{tot} = {100*n_same/max(1,tot):.1f}%   불일치 {n_diff}   건너뜀 {n_skip}")


if __name__ == "__main__":
    main()

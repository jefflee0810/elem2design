"""Find text elements whose wrap-to-fit break is an artifact of crello's box width, not the design.

With the renderer wrapping to the box, the box width decides the line breaking -- and crello's boxes
are arbitrary. Two things give a break away as noise:

  * the box is narrower than the element's own longest word, so the text cannot fit it at all and
    the break points are whatever falls out ("Let's escape toNeverland" -> Let's / escape / to…)
  * the break disappears when the box grows 5% ("2 FREE" / "DRINKS", "MLK" / "DAY", "to" / "improve")

Neither is fixable by a rule -- the answer is usually a smaller font, sometimes a different box -- so
this only produces the review queue. `serve_curation_editor.py --suspects` reads the output.

Sources match the final pipeline exactly: text and font/size from `<split>_edited.json`, the
wrap/overflow policy from the editor's edits with clip_review `keep` as the fallback.

Usage:
    source setup_env.sh curation
    python dataset/src/crello/find_suspect_breaks.py \
        --json-dir dataset/dataset/json --json-suffix _edited \
        --edits dataset/dataset/curation/curation_edits.jsonl \
        --decisions dataset/dataset/curation/clip_review/decisions.tsv \
        --out dataset/dataset/curation/suspect_breaks.jsonl
"""
import argparse
import csv
import json
import os
import re

from tqdm import tqdm

from layoutlib.hfds import hfds_factory, hfds_helper_factory
from opencole.renderer.renderer import ExampleRenderer
from opencole.renderer.auto_line import _text_width, wrap_to_box

DATASET = "crello"
_ELE_IMG = re.compile(r"ele_(\d+)\.png")
GPT_ELE = re.compile(r'\{[^{}]*?"index"[^{}]*?\}')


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
            if "font" in o and "index" in o:
                out[o["index"]] = o
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--json-dir", default="dataset/dataset/json")
    p.add_argument("--json-suffix", default="_edited")
    p.add_argument("--edits", default="dataset/dataset/curation/curation_edits.jsonl")
    p.add_argument("--decisions", default="dataset/dataset/curation/clip_review/decisions.tsv")
    p.add_argument("--out", required=True)
    p.add_argument("--slack", type=float, default=0.05, help="widen the box by this and re-wrap")
    args = p.parse_args()

    edits = {}
    if os.path.exists(args.edits):
        for line in open(args.edits):
            line = line.strip()
            if line:
                r = json.loads(line)
                edits[(r["id"], int(r["elem"]))] = r
    keep = set()
    if os.path.exists(args.decisions):
        for r in csv.DictReader(open(args.decisions, newline=""), delimiter="\t"):
            if (r.get("decision") or "").strip().lower() == "keep":
                keep.add((r["id"], int(r["elem"])))

    dd = hfds_factory(DATASET)
    rows = []
    for split in ["train", "test"]:
        path = f"{args.json_dir}/{split}{args.json_suffix}.json"
        if not os.path.exists(path):
            continue
        helper = hfds_helper_factory(DATASET, features=dd[split].features)
        ExampleRenderer(features=helper.renderer_features)          # loads the font manager
        idx = {x: i for i, x in enumerate(dd[split]["id"])}
        for entry in tqdm(json.load(open(path)), desc=split):
            did = entry["id"].split("__")[0]
            if did not in idx:
                continue
            ex = dd[split][idx[did]]
            W, _ = helper.get_canvas_size(ex)
            cm = {i: int(m.group(1)) for i, q in enumerate(entry.get("render_image", []))
                  if (m := _ELE_IMG.search(q))}
            gp = gpt_elements(entry)
            for i, ci in cm.items():
                o = gp.get(i)
                if o is None or ci >= ex["length"]:
                    continue
                k = (did, i)
                wrapping = (not edits[k].get("nowrap")) if k in edits else (k not in keep)
                if not wrapping:                     # overflow on purpose: no break to question
                    continue
                text = entry["render_text"][i]
                toks = [t for t in re.split(r"\s+", text) if t]
                if not toks:
                    continue
                fam, isz = o["font"], int(o["font_size"])
                ls, cap = ex["letter_spacing"][ci], bool(ex["capitalize"][ci])
                bw = ex["width"][ci] * W
                now = wrap_to_box(text, bw, fam, isz, ls, cap)
                wider = wrap_to_box(text, bw * (1.0 + args.slack), fam, isz, ls, cap)
                why = None
                if max(_text_width(t, fam, isz, ls, cap) for t in toks) > bw:
                    why = "token-wider-than-box"
                elif len(now.split("\n")) > len(wider.split("\n")):
                    why = "marginal-break"
                if why is None:
                    continue
                rows.append({"split": split, "id": did, "elem": i, "why": why,
                             "lines_now": now.split("\n"), "lines_wider": wider.split("\n")})

    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_designs = len({(r["split"], r["id"]) for r in rows})
    print(f"wrote {args.out}: {len(rows)} elements over {n_designs} designs")
    for w in ("token-wider-than-box", "marginal-break"):
        print(f"  {w}: {sum(1 for r in rows if r['why'] == w)}")


if __name__ == "__main__":
    main()

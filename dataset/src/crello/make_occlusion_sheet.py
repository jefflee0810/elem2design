"""Contact sheets for text that a later-drawn image/svg element actually hides.

Reads `find_text_occlusion.py` output. Per occluded text element, three panels cropped to the text's
ink, so the reviewer can see what is lost and decide whether it is intentional:

    PREVIEW    crello's own render (composited onto white -- see wrap_oracle.preview_rgb)
    CURRENT    what we render, i.e. `crello_images_revised/<id>/layer_4.png` recomputed
    TEXT ONLY  the text element alone, with the hidden ink tinted RED

The question is "is the text supposed to be covered?" -- a badge deliberately sitting over a
watermark is fine, a headline swallowed by a photo is not. PREVIEW settles it: if crello shows the
text too, our draw order or geometry is wrong; if crello hides it as well, the design intends it.

Alongside the sheets a `decisions.tsv` is written with one row per element, ordered worst-first, for
the reviewer to fill in the `decision` column (keep / fix / unsure).

Usage:
    python dataset/src/crello/make_occlusion_sheet.py \
        --occlusion dataset/dataset/curation/text_occlusion_train.jsonl \
                    dataset/dataset/curation/text_occlusion_test.jsonl \
        --json-dir dataset/dataset/json --json-suffix _curated_final \
        --min-hidden 0.05 --out dataset/dataset/curation/occlusion_review
"""
import argparse
import json
import os

os.environ.setdefault("OPENCOLE_WRAP_TEXT", "1")     # must precede the renderer import

import numpy as np                                                       # noqa: E402
from PIL import Image, ImageDraw, ImageFont                              # noqa: E402
from tqdm import tqdm                                                    # noqa: E402

import datasets as ds                                                    # noqa: E402
from layoutlib.hfds import hfds_factory, hfds_helper_factory             # noqa: E402
from opencole.renderer.renderer import ExampleRenderer                   # noqa: E402

try:
    from crello.find_text_occlusion import (canvas_size, curated_example, flip_delta, subset, THR)
    from crello.wrap_oracle import preview_rgb
except ImportError:
    from find_text_occlusion import canvas_size, curated_example, flip_delta, subset, THR
    from wrap_oracle import preview_rgb

PANEL = 300
PAD = 10
ROWS = 5
# only DejaVu/Lato are installed here, so every label has to stay ASCII
LABELS = ("PREVIEW  (crello)", "CURRENT  (ours)", "TEXT ONLY  red = hidden ink")


def _font(size=13):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def crop(arr, box, pad_frac=0.45):
    """Crop to `box` with context around it, then letterbox into a PANEL square."""
    h, w = arr.shape[:2]
    x0, y0, x1, y1 = box
    mx, my = (x1 - x0) * pad_frac + 8, (y1 - y0) * pad_frac + 8
    x0, y0 = max(0, int(x0 - mx)), max(0, int(y0 - my))
    x1, y1 = min(w, int(x1 + mx)), min(h, int(y1 + my))
    if x1 <= x0 or y1 <= y0:
        x0, y0, x1, y1 = 0, 0, w, h
    im = Image.fromarray(arr[y0:y1, x0:x1])
    s = min(PANEL / im.width, PANEL / im.height)
    im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.LANCZOS)
    out = Image.new("RGB", (PANEL, PANEL), (28, 28, 30))
    out.paste(im, ((PANEL - im.width) // 2, (PANEL - im.height) // 2))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--occlusion", nargs="+", required=True)
    p.add_argument("--json-dir", default="dataset/dataset/json")
    p.add_argument("--json-suffix", default="_curated_final")
    p.add_argument("--min-hidden", type=float, default=0.05)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    rows = []
    for f in args.occlusion:
        if not os.path.exists(f):
            continue
        for line in open(f):
            line = line.strip()
            if line:
                r = json.loads(line)
                if max(r["hidden"], r.get("dimmed", 0)) >= args.min_hidden:
                    rows.append(r)
    rows.sort(key=lambda r: -r["hidden"])
    if args.limit:
        rows = rows[:args.limit]
    os.makedirs(args.out, exist_ok=True)

    ds.disable_progress_bars()
    dd = hfds_factory("crello")
    entries, helpers, id2idx = {}, {}, {}
    for split in sorted({r["split"] for r in rows}):
        helpers[split] = hfds_helper_factory("crello", features=dd[split].features)
        id2idx[split] = {x: i for i, x in enumerate(dd[split]["id"])}
        path = f"{args.json_dir}/{split}{args.json_suffix}.json"
        entries[split] = {e["id"].split("__")[0]: e for e in json.load(open(path))}
    any_split = next(iter(helpers))
    renderer = ExampleRenderer(features=helpers[any_split].renderer_features)
    font, small = _font(13), _font(11)

    tsv = open(f"{args.out}/decisions.tsv", "w")
    tsv.write("decision\tsheet\trow\tsplit\tid\telem\tcrello\thidden\tdimmed\toccluders\ttext\n")

    per = ROWS
    n_sheets = (len(rows) + per - 1) // per
    for s in tqdm(range(n_sheets), desc="sheets"):
        chunk = rows[s * per:(s + 1) * per]
        W_img = PAD + 3 * (PANEL + PAD) + 430
        H_img = PAD + len(chunk) * (PANEL + 26 + PAD)
        sheet = Image.new("RGB", (W_img, H_img), (18, 18, 20))
        dr = ImageDraw.Draw(sheet)
        for k, r in enumerate(chunk):
            split, did, ci = r["split"], r["id"], r["crello"]
            y = PAD + k * (PANEL + 26 + PAD)
            helper = helpers[split]
            ex0 = dd[split][id2idx[split][did]]
            entry = entries[split][did]
            Wc, Hc = canvas_size(entry["conversations"][0]["value"])
            fam_feat = helper.features["font"].feature
            type_feat = helper.features["type"].feature
            ex, _ = curated_example(entry, ex0, helper, Wc, Hc, fam_feat, type_feat,
                                    helper.text_element_type_name)
            ms = max(Wc, Hc)

            pv = preview_rgb(ex0["preview"], size=(ms, int(ms * Hc / Wc)) if Wc >= Hc
                             else (int(ms * Wc / Hc), ms))
            cur = np.asarray(Image.open(__import__("io").BytesIO(
                renderer.render(example=helper.convert_for_renderer(ex), max_size=ms))).convert("RGB"))

            iso = flip_delta(subset(ex, [ci]), 0, helper, renderer, ms)
            keep = sorted([ci] + [o["crello"] for o in r["occluders"]]) or [ci]
            d = flip_delta(subset(ex, keep), keep.index(ci), helper, renderer, ms)
            hh, ww = min(iso.shape[0], d.shape[0]), min(iso.shape[1], d.shape[1])
            total, alive = iso[:hh, :ww] > THR, d[:hh, :ww] > THR
            solo = np.full((hh, ww, 3), 245, np.uint8)
            solo[total] = (40, 40, 40)
            solo[total & ~alive] = (230, 40, 40)             # the ink that never reaches the canvas

            box = r["ink_bbox"]
            for c, arr in enumerate((pv, cur, solo)):
                sheet.paste(crop(arr, box), (PAD + c * (PANEL + PAD), y + 22))
                dr.text((PAD + c * (PANEL + PAD), y + 6), LABELS[c], font=small, fill=(150, 150, 160))

            tx = PAD + 3 * (PANEL + PAD)
            occ = ", ".join(f"{o['type'].replace('Element','')}#{o['crello']} {o['hidden']:.0%}"
                            for o in r["occluders"]) or "-"
            lines = [f"[{s:03d}:{k}]  {did}", f"{split}  elem {r['elem']} (crello {ci})",
                     f"HIDDEN {r['hidden']:.0%}    dimmed {r.get('dimmed',0):.0%}",
                     f"covered by: {occ}", "", "text:"]
            t = (r["text"] or "").replace("\n", " / ")
            lines += [t[i:i + 44] for i in range(0, min(len(t), 176), 44)]
            for li, ln in enumerate(lines):
                dr.text((tx, y + 24 + li * 17), ln, font=font,
                        fill=(240, 200, 90) if li == 0 else (215, 215, 220))
            tsv.write(f"\t{s:03d}\t{k}\t{split}\t{did}\t{r['elem']}\t{ci}\t{r['hidden']}\t"
                      f"{r.get('dimmed',0)}\t{occ}\t{(r['text'] or '').replace(chr(10), chr(92)+'n')}\n")
        sheet.save(f"{args.out}/sheet_{s:03d}.png")
    tsv.close()
    print(f"wrote {n_sheets} sheets ({len(rows)} elements) -> {args.out}")


if __name__ == "__main__":
    main()

"""Collect every image the deck needs as a data URI, sized down so the page stays well under 16MB."""
import base64
import io
import json
import os

from PIL import Image

D = "/data/jaeho/jaeho/RESULTS/PIPELINE_TEST/run2/5a13faffd8141396fe9968a2"
GT = "/data2/jaeho/crello_images_revised/5a13faffd8141396fe9968a2/layer_4.png"
OUT = "/home/cvlab19/project/jaeho/.claude_cfg/jobs/48bd811f/tmp/assets.json"
meta = json.load(open(f"{D}/meta.json"))


def uri(path, box, *, flatten=True, fmt="JPEG", q=80):
    im = Image.open(path)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        if flatten:
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, im).convert("RGB")
        else:
            fmt, q = "PNG", None
    else:
        im = im.convert("RGB")
    im.thumbnail((box, box), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, fmt, **({"quality": q, "optimize": True} if fmt == "JPEG" else {"optimize": True}))
    mime = "jpeg" if fmt == "JPEG" else "png"
    return f"data:image/{mime};base64," + base64.b64encode(buf.getvalue()).decode()


A = {}
A["gt"] = uri(GT, 560)
A["final"] = uri(f"{D}/final.png", 560)

# a readable sample of the supplied element assets, labelled by element id
picks = [0, 14, 1, 3, 9, 17, 21, 23]
A["elements"] = [{"id": i, "src": uri(meta["asset_paths"][i], 190)} for i in picks]
A["refs"] = [uri(f"/data2/jaeho/crello_images_revised/{r}/layer_4.png", 190)
             for r in meta["reference_ids"]]

A["turns"] = []
for t in sorted(x for x in os.listdir(D) if x.startswith("turn_")):
    td = f"{D}/{t}"
    plan = json.load(open(f"{td}/planner_plan.json"))["turn_plan"]
    judge = json.load(open(f"{td}/judge.json"))
    cm = json.load(open(f"{td}/cand_meta.json"))
    A["turns"].append({
        "name": t,
        "plan": plan,
        "judge": judge,
        "distinct": cm.get("distinct"),
        "canvas": uri(f"{td}/canvas.png", 460),
        "cands": [uri(f"{td}/cand_{k}.png", 330) for k in range(3)],
        "planner_prompt": open(f"{td}/planner_prompt.txt").read(),
        "planner_raw": open(f"{td}/planner_raw.txt").read(),
        "predictor_prompt": open(f"{td}/predictor_prompt.txt").read(),
        "accepted": open(f"{td}/accepted.txt").read(),
        "n_planner_img": len(json.load(open(f"{td}/planner_images.json"))),
        "n_pred_img": len(json.load(open(f"{td}/predictor_images.json"))),
    })

A["meta"] = {k: meta[k] for k in ("design_id", "canvas", "n_elements", "title", "intention",
                                  "render_text", "image_element_ids", "reference_ids")}
json.dump(A, open(OUT, "w"))
print(f"assets -> {OUT}  ({os.path.getsize(OUT)/1e6:.1f} MB)")
print(f"turns {len(A['turns'])}, elements {len(A['elements'])}, refs {len(A['refs'])}")

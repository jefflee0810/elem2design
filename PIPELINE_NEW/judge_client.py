"""Judge: picks which candidate render best matches the turn's plan.

Spoken to over the OpenAI chat-completions protocol, so the local Qwen3.5-9B vLLM server can be
swapped for a hosted model by changing `--judge-url` and `--judge-model` alone.

Candidates are numbered from 0, the same index as `cand_<k>.png` and as `judge.json`'s `chosen`,
so nothing has to be converted between the prompt and the artifacts.

The candidate images are interleaved with `[CANDIDATE k]` text parts rather than appended as a bare
run of images. A model given N unlabelled images routinely returns an index that does not correspond
to the image it described; the labels are what bind index to picture.

Nothing here raises: a judge failure falls back to candidate 0 and records why, because losing the
whole design to a flaky HTTP call is far worse than taking the first candidate.
"""
from __future__ import annotations

import base64
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common.http import post_json, wait_for  # noqa: E402
from common.parsing import parse_judge_pick  # noqa: E402
from common.prompt_render import JUDGE, load_prompt, render_template  # noqa: E402

MAX_SIDE = 768  # keeps the request ~1 MB for N=3 and the vision token count bounded


def _data_url(path: str) -> str:
    from PIL import Image

    img = Image.open(path).convert("RGB")
    if max(img.size) > MAX_SIDE:
        scale = MAX_SIDE / max(img.size)
        img = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))))
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class JudgeClient:
    def __init__(self, url: str = "http://127.0.0.1:18011",
                 model: str = "qwen3.5-9b-judge", timeout: float = 300.0, retries: int = 2,
                 max_images: int = 0):
        self.url = url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.retries = retries
        # vLLM enforces --limit-mm-per-prompt and answers 400 when a request goes over. 0 asks the
        # server what it allows; anything else pins it. Exceeding it costs the whole judgment, so
        # the request is trimmed rather than sent to fail.
        self.max_images = max_images or self._server_image_limit()

    def _server_image_limit(self) -> int:
        """What the server says it accepts, or a conservative 10 if it will not say."""
        import json
        import urllib.request

        try:
            with urllib.request.urlopen(f"{self.url}/v1/models", timeout=5) as r:
                info = json.loads(r.read())["data"][0]
            lim = (info.get("max_mm_per_prompt") or {}).get("image")
            if isinstance(lim, int) and lim > 0:
                return lim
        except Exception:
            pass
        return 10

    def ready(self, timeout: float = 1800.0) -> bool:
        return wait_for(f"{self.url}/v1/models", timeout=timeout, label="judge")

    def choose(self, turn_plan: dict, canvas_w: int, canvas_h: int, target_lines: str,
               candidate_paths: list[str], *, previous_canvas: str | None = None,
               asset_paths: list[str] | None = None,
               candidate_ids: list[int] | None = None):
        """(candidate id, info). `info` carries the prompt, raw reply and how the id was obtained.

        `candidate_ids` are the numbers the candidates are labelled with, and the number returned is
        one of them -- so `[CANDIDATE 3]` is `cand_3.png` and a reply of 3 means candidate 3, with
        no position-to-index translation anywhere. Defaults to 0..n-1.
        """
        import json

        n = len(candidate_paths)
        ids = list(candidate_ids) if candidate_ids is not None else list(range(n))
        if len(ids) != n:
            raise ValueError(f"{len(ids)} candidate ids for {n} candidates")
        if n == 1:
            return ids[0], {"mode": "single", "prompt": "", "raw": ""}

        # `target_lines` marks each image element as `asset=<image>` -- a real image slot, the same
        # pictures the predictor is shown. Those come FIRST in the prompt, before the canvas and the
        # candidates, so their paths have to lead the image list in exactly that order.
        #
        # They used to be missing entirely: the slots were there, the pictures were not, so every
        # picture shifted up by the number of asset slots. Replaying the 1561 saved prompts: 1046
        # (67%) were affected, 150 of them had EVERY candidate image swallowed by the asset slots,
        # and in none of the 1046 did a `[CANDIDATE k]` label ever get cand_k.png -- so those
        # choices were meaningless with respect to the pictures. The count check below is what
        # makes that loud instead of silent.
        images: list[str] = [p for p in (asset_paths or []) if p and os.path.exists(p)]

        # If the request would exceed the server's image limit, drop ASSETS -- never candidates.
        # A judgment made without seeing one element's artwork is still a judgment; one made
        # without seeing the candidates is not.
        budget = self.max_images - n - (1 if previous_canvas and os.path.exists(previous_canvas)
                                        else 0)
        trimmed = 0
        if len(images) > max(0, budget):
            trimmed = len(images) - max(0, budget)
            images = images[: max(0, budget)]
        kept_assets = len(images)          # count now: the canvas and candidates follow

        block_lines = []
        if previous_canvas and os.path.exists(previous_canvas):
            block_lines.append("[CANVAS BEFORE THIS TURN]\n<image>\n")
            images.append(previous_canvas)
        for cid, p in zip(ids, candidate_paths):     # labelled by id, matching cand_<id>.png
            block_lines.append(f"[CANDIDATE {cid}]\n<image>\n")
            images.append(p)

        if trimmed:
            # take the markers off the LAST `trimmed` image-element lines, so the slots that remain
            # line up with the assets that were kept
            out, seen = [], 0
            for line in target_lines.split("\n"):
                if "asset=<image>" in line:
                    seen += 1
                    if seen > kept_assets:
                        line = line.replace(", asset=<image>", "").replace(" asset=<image>", "")
                out.append(line)
            target_lines = "\n".join(out)

        text = render_template(load_prompt(JUDGE), {
            "canvas_width": str(canvas_w),
            "canvas_height": str(canvas_h),
            "current_group": json.dumps(turn_plan, ensure_ascii=False, indent=2),
            "target_group_elements": target_lines,
            "candidate_block": "\n".join(block_lines),
            "n_candidates": str(n),
            "max_candidate": str(max(ids)),
            "candidate_ids": ", ".join(str(i) for i in ids),
        })

        # Every `<image>` is filled positionally, so a slot with no picture behind it silently
        # shifts every later image. Refuse to send a request that cannot line up.
        if text.count("<image>") != len(images):
            return ids[0], {"mode": "slot_mismatch", "prompt": text, "raw": "",
                            "assets_trimmed": trimmed,
                            "error": f"{text.count('<image>')} slots vs {len(images)} images"}

        # split on the slots so each image becomes its own content part, in order
        parts, chunks = [], text.split("<image>")
        for i, chunk in enumerate(chunks):
            if chunk:
                parts.append({"type": "text", "text": chunk})
            if i < len(images):
                parts.append({"type": "image_url", "image_url": {"url": _data_url(images[i])}})

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": parts}],
            "max_tokens": 256,
            "temperature": 0.0,
            "top_p": 1.0,
            # Qwen3.5 can otherwise spend the whole budget inside <think> and return nothing
            "chat_template_kwargs": {"enable_thinking": False},
        }
        try:
            resp = post_json(f"{self.url}/v1/chat/completions", payload,
                             timeout=self.timeout, retries=self.retries)
            raw = resp["choices"][0]["message"]["content"] or ""
        except Exception as exc:
            return ids[0], {"mode": "http_error", "error": str(exc), "prompt": text, "raw": "",
                            "assets_trimmed": trimmed}

        pick, info = parse_judge_pick(raw, ids, prompt=text)
        if trimmed:
            info["assets_trimmed"] = trimmed
        return pick, info

"""Qwen3-VL planner as a small HTTP service (env `e2d_junhwan`, transformers 5.3.0).

It lives in its own process because the predictor pins transformers 4.44.2 and the two cannot
coexist. The service is stateless -- the orchestrator owns the conversation and resends it every
turn -- so it can be restarted mid-run and every request stays replayable from the run log.

Two things must match training exactly or the model silently answers from the wrong distribution:

  * the prompt is a RAW `<|im_start|>` string with no system message. `sft_dataset.py` built the
    training text by hand and `use_default_system_message()` is False for qwen3_vl, so
    `apply_chat_template` would prepend a system block that was never there.
  * the vision merger weights are NOT in the LoRA adapter -- they are in `non_lora_state_dict.bin`.
    They load with `strict=False`, which means a prefix mismatch loads NOTHING and leaves a randomly
    initialised merger that still produces fluent, entirely wrong plans. Hence the hard assert.
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time

POSTERGEN_SRC = "/home/cvlab19/project/junhwan/POSTERGEN/Qwen-VL-Series-Finetune/src"
DEFAULT_MODEL = ("/mnt/sda1/junhwan/POSTERGEN/checkpoints/"
                 "qwen3vl-8b-planner-w-retrieve-new-data-vision-frozen-6ep-b3")
# from finetune_planner_w_retrieve_lora.sh -- resizing differently changes the patch grid
IMAGE_MIN_PIXELS = 64 * 32 * 32
IMAGE_MAX_PIXELS = 256 * 32 * 32

_STATE: dict = {}
_LOCK = threading.Lock()


def alpha_bg_of(model_path: str) -> str:
    """What went behind transparent element pixels when these weights were trained.

    Training stamps `alpha_bg.txt` next to the weights; a checkpoint without one predates the
    setting and saw `qwen_vl_utils.to_rgb`'s white. The planner reads the same stamp as the
    predictor because both go through `dataset.data_utils.get_image_info`, and a model shown a
    background it never trained on just looks like a worse model.
    """
    for d in (model_path, os.path.dirname(os.path.normpath(model_path))):
        q = os.path.join(d, "alpha_bg.txt")
        if os.path.exists(q):
            with open(q, encoding="utf-8") as fh:
                v = fh.read().strip()
            if v:
                return v
    return "white"


def load_planner(model_path: str, device: str = "cuda"):
    # data_utils reads ALPHA_BG once, at import; this has to be set before that happens
    bg = alpha_bg_of(model_path)
    os.environ["ALPHA_BG"] = bg
    print(f"[planner] alpha background: {bg}")

    import torch
    from peft import PeftModel
    from transformers import AutoConfig, AutoProcessor

    if POSTERGEN_SRC not in sys.path:
        sys.path.insert(0, POSTERGEN_SRC)
    from model.load_model import load_qwen_vl_generation_model

    cfg = AutoConfig.from_pretrained(model_path)
    base = _base_model_path(model_path)
    print(f"[planner] base   = {base}")
    print(f"[planner] adapter= {model_path}")

    processor = AutoProcessor.from_pretrained(base)
    model = load_qwen_vl_generation_model(
        base, config=cfg, dtype=torch.bfloat16, low_cpu_mem_usage=True,
        device_map={"": device}, attn_implementation="sdpa",
    )

    merger = os.path.join(model_path, "non_lora_state_dict.bin")
    if os.path.exists(merger):
        sd = torch.load(merger, map_location="cpu", weights_only=True)
        sd = {(k[len("base_model."):] if k.startswith("base_model.") else k): v for k, v in sd.items()}
        if any(k.startswith("model.model.") for k in sd):
            sd = {(k[len("model."):] if k.startswith("model.") else k): v for k, v in sd.items()}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        # strict=False would happily load zero of them; a randomly initialised merger is the one
        # failure mode that produces confident garbage instead of an error.
        assert not unexpected, f"non_lora_state_dict keys did not match the model: {unexpected[:5]}"
        print(f"[planner] vision merger: loaded {len(sd)} tensors, 0 unexpected")
    else:
        raise SystemExit(f"[planner] missing {merger}")

    model = PeftModel.from_pretrained(model, model_path)
    model = model.merge_and_unload().eval()
    print("[planner] LoRA merged, ready")
    return processor, model


def _base_model_path(model_path: str) -> str:
    import json

    with open(os.path.join(model_path, "adapter_config.json")) as fh:
        return json.load(fh)["base_model_name_or_path"]


def build_prompt(turns: list[dict]) -> tuple[str, list[str]]:
    """Reproduce the training string. `turns` is [{user_text, images, assistant_text?}, ...]."""
    from dataset.data_utils import replace_image_tokens

    parts, images = [], []
    for t in turns:
        parts.append("<|im_start|>user\n" + replace_image_tokens(t["user_text"])
                     + "<|im_end|>\n<|im_start|>assistant\n")
        images.extend(t.get("images") or [])
        if t.get("assistant_text") is not None:
            parts.append(t["assistant_text"] + "<|im_end|>\n")
    prompt = "".join(parts)
    n_slots = prompt.count("<|image_pad|>")
    if n_slots != len(images):
        raise ValueError(f"{n_slots} image placeholders but {len(images)} image paths")
    return prompt, images


def generate(processor, model, turns, *, max_new_tokens=768, temperature=0.0, top_p=1.0):
    import torch
    from dataset.data_utils import get_image_info

    prompt, image_paths = build_prompt(turns)
    pixel_inputs = [
        get_image_info(p, IMAGE_MIN_PIXELS, IMAGE_MAX_PIXELS, None, None, image_patch_size=16)
        for p in image_paths
    ]
    inputs = processor(
        text=[prompt], images=pixel_inputs or None, padding=False,
        do_resize=False,  # get_image_info already resized; resizing twice changes the grid
        return_tensors="pt",
    ).to(model.device)
    n_in = inputs["input_ids"].shape[1]
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            top_p=top_p if temperature > 0 else None,
            use_cache=True,
            pad_token_id=processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id,
        )
    text = processor.tokenizer.decode(
        out[0, n_in:], skip_special_tokens=True, clean_up_tokenization_spaces=False
    ).strip()
    return text, n_in, int(out.shape[1] - n_in)


# Defined at module level on purpose: with `from __future__ import annotations` every annotation is
# a string, and FastAPI resolves `req: PlanRequest` against the MODULE globals. A model defined
# inside make_app() is invisible there, and FastAPI silently degrades it to a query parameter (422
# "field required" on every POST).
try:
    from pydantic import BaseModel

    class Turn(BaseModel):
        user_text: str
        images: list = []
        assistant_text: object = None

    class PlanRequest(BaseModel):
        design_id: str = ""
        turns: list
        max_new_tokens: int = 768
        temperature: float = 0.0
        top_p: float = 1.0
except ImportError:  # only needed when the server actually runs
    Turn = PlanRequest = None


def make_app(processor, model, model_path):
    from fastapi import FastAPI

    app = FastAPI()

    @app.get("/health")
    def health():
        return {"ok": True, "model": model_path, "device": str(model.device)}

    @app.post("/plan")
    def plan(req: PlanRequest):
        t0 = time.time()
        turns = [t if isinstance(t, dict) else t.model_dump() for t in req.turns]
        with _LOCK:
            try:
                text, n_in, n_out = generate(
                    processor, model, turns,
                    max_new_tokens=req.max_new_tokens,
                    temperature=req.temperature, top_p=req.top_p,
                )
            except Exception as exc:  # surface it to the caller instead of dying
                return {"error": f"{type(exc).__name__}: {exc}", "text": ""}
        return {
            "text": text, "prompt_tokens": n_in, "generated_tokens": n_out,
            "elapsed_s": round(time.time() - t0, 2),
        }

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18010)
    a = ap.parse_args()

    import uvicorn

    processor, model = load_planner(a.model)
    uvicorn.run(make_app(processor, model, a.model), host=a.host, port=a.port, workers=1)


if __name__ == "__main__":
    main()

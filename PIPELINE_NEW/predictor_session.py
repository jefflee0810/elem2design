"""The Qwen3-VL predictor, held in-process (env `jaeho_qwen`, transformers 5.3.0).

Replaces the LLaVA session for checkpoints trained by `Qwen-VL-Series-Finetune`. One session per
design; it owns the growing conversation, because the k-th `<image>` across the whole conversation
binds to the k-th image and a turn's images can only be committed once its answer is accepted.

Three things have to match the training run exactly or the model is fed something it never saw:

  * **the prompt string.** Training built `<|im_start|>user\\n…<|im_end|>\\n<|im_start|>assistant\\n`
    per turn with no system message (Qwen3-VL takes none). `planner_server.build_prompt` already
    reproduces that, so it is reused rather than re-derived.
  * **image sizing.** `--image_min_pixels 16384 --image_max_pixels 786432`, patch 16, and
    `do_resize=False` on the processor because `get_image_info` has already resized. Resizing twice
    changes the patch grid.
  * **visual pooling.** Training passed `--visual_pooling 64`, which pools each image's merger
    output to 64 tokens *and* collapses its `<|image_pad|>` run to match. The forward patch does the
    first half; the second half is `collapse_image_token_runs`, and it has to be applied here too --
    leave it out and the run stays full length while the features are pooled, which surfaces as
    "Image features and image tokens do not match".

Coordinates come out as raw pixels, not `pos_N`: the checkpoint was trained on
`predictor_train_pixel.json`. `parsing._clamp_pos` passes numbers through untouched and
`unmap_pos_tokens` is a no-op without `pos_`, so the render path needs no change.
"""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import prompt_render as pr  # noqa: E402

# ONLY this repo goes on the path. The planner's repo has its own `train` and `dataset` packages of
# the same names, and whichever lands first wins -- the predictor must resolve to the code that
# trained it, so the two agents stay in separate processes.
QWEN_SRC = "/home/cvlab19/project/jaeho/Qwen-VL-Series-Finetune/src"
# Trained on predictor_train_IG_order_pixel_sorted_h.json, so its `order` is a rank WITHIN the
# group, not a design-wide z-rank -- run this checkpoint with `--order-mode group`.
DEFAULT_MODEL = ("/mnt/storage/jaeho/Trained_models/Qwen3-VL-8B-Instruct/"
                 "PIPELINE_NEW_PIXEL_SORTED_H/checkpoint-2556")

# from the training run (wandb metadata of run-20260813_192235): resizing or pooling differently
# would hand the model a different picture than it was trained on
IMAGE_MIN_PIXELS = 16 * 32 * 32
IMAGE_MAX_PIXELS = 768 * 32 * 32
VISUAL_POOLING = 64
PATCH_SIZE = 16


def _add_paths():
    if QWEN_SRC not in sys.path:
        sys.path.insert(0, QWEN_SRC)


def alpha_bg_of(model_path: str) -> str:
    """What went behind transparent element pixels when these weights were trained.

    Training writes `alpha_bg.txt` next to the weights; a checkpoint without one predates the
    setting and saw `qwen_vl_utils.to_rgb`'s white. Reading it from the checkpoint is what keeps a
    model from being shown pictures it never trained on -- the alternative, an environment variable
    someone has to remember, fails silently and looks like a worse model.
    """
    for d in (model_path, os.path.dirname(os.path.normpath(model_path))):
        p = os.path.join(d, "alpha_bg.txt")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                v = fh.read().strip()
            if v:
                return v
    return "white"


def load_predictor(model_path: str = DEFAULT_MODEL, *, visual_pooling: int = VISUAL_POOLING,
                   device: str = "cuda"):
    """(processor, model). Pooling is patched in BEFORE the model is built, as training did."""
    # before `dataset.data_utils` is imported: it reads ALPHA_BG once, at module level
    bg = alpha_bg_of(model_path)
    os.environ["ALPHA_BG"] = bg
    print(f"[predictor] alpha background: {bg}")
    _add_paths()
    import json

    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if visual_pooling:
        from train.monkey_patch_visual_pooling import replace_qwen3_vl_visual_pooling
        replace_qwen3_vl_visual_pooling(visual_pooling)

    with open(os.path.join(model_path, "adapter_config.json")) as fh:
        base = json.load(fh)["base_model_name_or_path"]

    processor = AutoProcessor.from_pretrained(base)
    model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16)

    merger = os.path.join(model_path, "non_lora_state_dict.bin")
    if os.path.exists(merger):
        sd = torch.load(merger, map_location="cpu", weights_only=True)
        sd = {k.replace("base_model.model.", "").replace("base_model.", ""): v
              for k, v in sd.items()}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        # strict=False silently accepts a wrong prefix and leaves the merger randomly initialised,
        # which produces confident nonsense rather than an error
        assert not unexpected, f"unexpected merger keys: {list(unexpected)[:4]}"
        print(f"[predictor] merger keys loaded: {len(sd)}")

    model = PeftModel.from_pretrained(model, model_path)
    model = model.merge_and_unload().to(device).eval()
    print(f"[predictor] {model_path}\n[predictor] base={base} pooling={visual_pooling} "
          f"min={IMAGE_MIN_PIXELS} max={IMAGE_MAX_PIXELS}")
    return processor, model


class QwenPredictorSession:
    def __init__(self, model, processor, record, *, visual_pooling: int = VISUAL_POOLING,
                 device: str = "cuda"):
        self.model = model
        self.proc = processor
        self.record = record
        self.device = device
        self.pool = visual_pooling
        self.turns: list[list] = []          # [[user_text, assistant_text, images], ...] committed
        self.images: list[str] = []          # flattened, aligned with the committed <image> slots
        self._pending: tuple | None = None
        self._canvas: str | None = None
        self._image_token_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")

    # ------------------------------------------------------------------ prompt
    def _build_turn(self, turn_plan: dict, target_ids):
        if not self.turns:
            return pr.predictor_first_turn(self.record, turn_plan, target_ids)
        if self._canvas is None:
            raise RuntimeError("continuation turn requires an accepted canvas")
        return pr.predictor_continue_turn(self.record, turn_plan, target_ids, self._canvas)

    def _prompt(self, user_text: str, turn_images):
        """Whole conversation as one string. Images are passed so build_prompt can check that the
        placeholder count still matches -- the one guard against a silent image/slot misalignment."""
        _add_paths()
        from servers.planner_server import build_prompt

        turns = [{"user_text": u, "images": im, "assistant_text": a} for u, a, im in self.turns]
        turns.append({"user_text": user_text, "images": list(turn_images)})
        prompt, images = build_prompt(turns)
        assert images == self.images + list(turn_images)
        return prompt

    # ------------------------------------------------------------------ sampling
    @torch.inference_mode()
    def sample(self, turn_plan: dict, target_ids, *, n: int = 3, temperature: float = 1.0,
               top_p: float = 0.95, max_new_tokens: int = 2048):
        _add_paths()
        from dataset.data_utils import get_image_info
        from train.monkey_patch_visual_pooling import collapse_image_token_runs

        if temperature <= 0 and n > 1:
            print(f"[predictor] temperature=0 -> sampling disabled, using n=1 instead of {n}")
            n = 1

        user_text, turn_images = self._build_turn(turn_plan, target_ids)
        paths = self.images + list(turn_images)
        prompt = self._prompt(user_text, turn_images)

        pixel_inputs = [get_image_info(p, IMAGE_MIN_PIXELS, IMAGE_MAX_PIXELS, None, None,
                                       PATCH_SIZE) for p in paths]
        inputs = self.proc(text=[prompt], images=pixel_inputs or None, padding=False,
                           do_resize=False, return_tensors="pt")
        if self.pool:
            keys = [k for k in ("attention_mask", "mm_token_type_ids") if k in inputs]
            out = collapse_image_token_runs(inputs["input_ids"], self._image_token_id, self.pool,
                                            *[inputs[k] for k in keys])
            inputs["input_ids"] = out[0] if keys else out
            for k, v in zip(keys, out[1:]):
                inputs[k] = v
        inputs = inputs.to(self.model.device)

        n_in = inputs["input_ids"].shape[1]
        gen = self.model.generate(
            **inputs,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            top_p=top_p if temperature > 0 else None,
            num_return_sequences=n,
            use_cache=True,
            pad_token_id=self.proc.tokenizer.pad_token_id or self.proc.tokenizer.eos_token_id,
            max_new_tokens=max_new_tokens,
        )
        cands = [self.proc.tokenizer.decode(g[n_in:], skip_special_tokens=True).strip()
                 for g in gen]
        self._pending = (user_text, list(turn_images))
        return cands, user_text, list(turn_images)

    def replay(self, turn_plan: dict, target_ids, assistant_text: str, canvas_path: str) -> None:
        """Commit a turn that already happened, without generating it.

        Rebuilding a session from a finished run needs the same conversation the run had, and
        `sample()` would spend a forward pass regenerating text we already know. This builds the
        user turn exactly as `sample()` would and commits the recorded answer against it.
        """
        user_text, turn_images = self._build_turn(turn_plan, target_ids)
        self._pending = (user_text, turn_images)
        self.accept(assistant_text, canvas_path)

    def accept(self, assistant_text: str, canvas_path: str) -> None:
        if self._pending is None:
            raise RuntimeError("accept() without a preceding sample()")
        user_text, turn_images = self._pending
        self.turns.append([user_text, assistant_text, list(turn_images)])
        self.images.extend(turn_images)
        self._canvas = canvas_path
        self._pending = None

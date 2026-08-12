"""The LLaVA-Llama predictor, held in-process (env `e2d`, transformers 4.44.2).

One session per design. It owns the growing multi-turn conversation and the image tensors that go
with it, because the two must stay positionally aligned: the k-th `<image>` across the whole
conversation binds to the k-th tensor, so a turn's tensors can only be committed once that turn's
answer is accepted.

Notes on the generation call, each of which differs from `llava/infer/infer.py` on purpose:

  * `num_return_sequences=n` in ONE call. `LlavaLlamaForCausalLM.generate` fuses the images into
    `inputs_embeds` before delegating to `super().generate`, so HF expands `inputs_embeds` and
    `attention_mask` cleanly and the vision tower + prefill run once instead of n times.
  * because it generates from `inputs_embeds`, the returned ids are ONLY the new tokens -- there is
    no prompt prefix to strip.
  * `use_cache=True` explicitly: the checkpoint's config.json sets `use_cache: false`, which
    `GenerationConfig.from_model_config` would inherit, silently disabling the KV cache.
  * `attention_mask` is all-ones rather than `input_ids.ne(pad_token_id)`. Llama-3.1 has no unk
    token, so infer.py's `pad_token_id = unk or 0` masks token id 0, which is a real token. Batch
    is 1 here, so there is nothing to mask.
"""
from __future__ import annotations

import os
import sys

import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import prompt_render as pr  # noqa: E402

REPO_ROOT = "/home/cvlab19/project/jaeho/elem2design"
DEFAULT_MODEL = "/data/jaeho/TRAINED_MODEL/Llama-3.1-8B_group_planning_multiturn_discretized_final/checkpoint-2840"


def load_predictor(model_path: str = DEFAULT_MODEL, model_base: str | None = None):
    """(tokenizer, model, image_processor). Registers pos_0..pos_223 and restores their embeddings."""
    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)
    from llava.infer.infer import resolve_model_base
    from llava.model.builder import load_pretrained_model

    base = resolve_model_base(model_path, model_base)
    tokenizer, model, image_processor, _ = load_pretrained_model(model_path, base)
    tokenizer.pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    model = model.to("cuda").eval()
    n_pos = sum(1 for t in tokenizer.get_vocab() if t.startswith("pos_"))
    print(f"[predictor] vocab={len(tokenizer)} pos_tokens={n_pos} base={base}")
    return tokenizer, model, image_processor


def _white_rgb(img: Image.Image) -> Image.Image:
    img = img.convert("RGBA")
    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    return Image.alpha_composite(bg, img).convert("RGB")


def _expand2square(img: Image.Image, color) -> Image.Image:
    w, h = img.size
    if w == h:
        return img
    side = max(w, h)
    out = Image.new(img.mode, (side, side), color)
    out.paste(img, ((side - w) // 2, 0) if w > h else (0, (side - h) // 2))
    return out


class PredictorSession:
    def __init__(self, model, tokenizer, image_processor, record, device: str = "cuda"):
        self.model = model
        self.tok = tokenizer
        self.proc = image_processor
        self.record = record
        self.device = device
        self.turns: list[list] = []          # [[user_text, assistant_text|None], ...] committed
        self.tensors: list[torch.Tensor] = []  # committed, aligned with committed <image> slots
        self._pending: tuple | None = None    # (user_text, images, tensors) awaiting accept()
        self._cache: dict[str, torch.Tensor] = {}
        self._canvas: str | None = None       # accepted render, consumed by the next turn

    # ------------------------------------------------------------------ images
    def _tensor(self, path: str) -> torch.Tensor:
        if path in self._cache:
            return self._cache[path]
        try:
            img = _white_rgb(Image.open(path))
            img = _expand2square(img, tuple(int(x * 255) for x in self.proc.image_mean))
            t = self.proc.preprocess(img, return_tensors="pt",
                                     input_data_format="channels_last")["pixel_values"][0]
        except Exception as exc:
            print(f"[predictor] image failed {path}: {exc}")
            t = torch.zeros(3, 336, 336)
        self._cache[path] = t
        return t

    # ------------------------------------------------------------------ prompt
    def _build_turn(self, turn_plan: dict, target_ids):
        if not self.turns:
            return pr.predictor_first_turn(self.record, turn_plan, target_ids)
        if self._canvas is None:
            raise RuntimeError("continuation turn requires an accepted canvas")
        return pr.predictor_continue_turn(self.record, turn_plan, target_ids, self._canvas)

    def _prompt(self, user_text: str) -> str:
        from llava.conversation import layout_conv

        conv = layout_conv.copy()
        conv.sep2 = self.tok.eos_token
        for u, a in self.turns:
            conv.append_message("human", u)
            conv.append_message("gpt", a)
        conv.append_message("human", user_text)
        conv.append_message("gpt", None)  # renders an open "gpt:" for generation
        return conv.get_prompt()

    # ------------------------------------------------------------------ sampling
    @torch.inference_mode()
    def sample(self, turn_plan: dict, target_ids, *, n: int = 3, temperature: float = 1.0,
               top_p: float = 0.95, max_new_tokens: int = 2048):
        from llava.mm_utils import tokenizer_image_token

        if temperature <= 0 and n > 1:
            # HF rejects num_return_sequences>1 without sampling, and n greedy samples would be
            # identical anyway -- collapse rather than crash mid-run.
            print(f"[predictor] temperature=0 -> sampling disabled, using n=1 instead of {n}")
            n = 1
        user_text, image_paths = self._build_turn(turn_plan, target_ids)
        turn_tensors = [self._tensor(p) for p in image_paths]

        input_ids = tokenizer_image_token(
            self._prompt(user_text), self.tok, return_tensors="pt"
        ).unsqueeze(0).to(self.device)
        images = torch.stack(self.tensors + turn_tensors).to(self.device, dtype=torch.float16)

        out = self.model.generate(
            input_ids,
            images=[images],
            attention_mask=torch.ones_like(input_ids),
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            top_p=top_p if temperature > 0 else None,
            num_return_sequences=n,
            use_cache=True,
            pad_token_id=self.tok.eos_token_id,
            max_new_tokens=max_new_tokens,
        )
        cands = [t.strip() for t in self.tok.batch_decode(out, skip_special_tokens=True)]
        self._pending = (user_text, image_paths, turn_tensors)
        return cands, user_text, image_paths

    def accept(self, assistant_text: str, canvas_path: str) -> None:
        if self._pending is None:
            raise RuntimeError("accept() without a preceding sample()")
        user_text, _, tensors = self._pending
        self.turns.append([user_text, assistant_text])
        self.tensors.extend(tensors)
        self._canvas = canvas_path
        self._pending = None

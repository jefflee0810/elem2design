"""One chat interface, two providers: a local vLLM server and the OpenAI API.

Both speak chat-completions with the same multimodal content parts, so a prompt can be tried
against Qwen locally and GPT hosted without touching anything above this file. What differs is
handled here and nowhere else:

  * auth -- vLLM needs none, OpenAI needs a key
  * thinking -- Qwen3.5 will otherwise burn the whole token budget inside <think> and return an
    empty string, so `chat_template_kwargs.enable_thinking=False` goes on vLLM requests only.
    Sending that key to OpenAI is a 400.
  * `max_tokens` vs `max_completion_tokens` -- the newer OpenAI models reject the old name.

Everything is stdlib urllib: `openai` is not installed in `e2d`, and adding a dependency to try a
prompt is not worth it.
"""
from __future__ import annotations

import base64
import io
import json
import os
import time
import urllib.error
import urllib.request

MAX_SIDE = 768          # keeps a 5-candidate request near 1MB and the vision tokens bounded


def data_url(path: str, max_side: int = MAX_SIDE) -> str:
    from PIL import Image

    img = Image.open(path).convert("RGB")
    if max(img.size) > max_side:
        s = max_side / max(img.size)
        img = img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))))
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build_parts(text: str, image_paths: list[str], max_side: int = MAX_SIDE) -> list[dict]:
    """Split the prompt on `<image>` so each picture becomes its own content part, in order.

    The images have to be interleaved with their labels rather than appended in a block: a model
    handed N unlabelled pictures routinely returns an index that does not match the one it just
    described.
    """
    parts, chunks = [], text.split("<image>")
    for i, chunk in enumerate(chunks):
        if chunk:
            parts.append({"type": "text", "text": chunk})
        if i < len(image_paths):
            parts.append({"type": "image_url",
                          "image_url": {"url": data_url(image_paths[i], max_side)}})
    return parts


class Backend:
    """A chat endpoint. `complete(parts) -> (text, info)` and never raises."""

    name = "base"

    def __init__(self, model: str, *, temperature: float = 0.0, max_tokens: int = 1024,
                 timeout: float = 300.0, retries: int = 2):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.retries = retries

    # -- subclass hooks
    def _url(self) -> str: ...
    def _headers(self) -> dict: return {"Content-Type": "application/json"}
    def _payload(self, parts) -> dict: ...

    def _adapt(self, payload: dict, error_body: str) -> dict | None:
        """A payload the server might accept instead, or None to give up.

        Model families differ in which optional fields they tolerate, and the list changes faster
        than this file does. Rather than keep an allowlist, send the request and let a rejection
        tell us what to drop.
        """
        return None

    def complete(self, parts: list[dict]) -> tuple[str, dict]:
        payload = self._payload(parts)
        last, dropped = None, []
        for attempt in range(self.retries + 1):
            t0 = time.time()
            body = json.dumps(payload).encode("utf-8")
            try:
                req = urllib.request.Request(self._url(), data=body, headers=self._headers())
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    obj = json.loads(resp.read().decode("utf-8"))
                choice = obj["choices"][0]
                msg = choice["message"]
                text = msg.get("content") or ""
                usage = obj.get("usage") or {}
                info = {
                    "backend": self.name, "model": self.model,
                    "seconds": round(time.time() - t0, 2),
                    "usage": usage,
                    "finish_reason": choice.get("finish_reason"),
                }
                if dropped:
                    info["dropped_fields"] = dropped
                if not text.strip():
                    # A reasoning model splits max_completion_tokens between thinking and the
                    # answer. If the thinking uses it all, `content` comes back EMPTY with
                    # finish_reason "length" -- which looks like a broken client rather than a
                    # budget problem, so say which it is.
                    reasoned = (usage.get("completion_tokens_details") or {}).get(
                        "reasoning_tokens")
                    info["error"] = (
                        f"the model returned no text (finish_reason={choice.get('finish_reason')!r}"
                        + (f", {reasoned} reasoning tokens" if reasoned else "")
                        + "). Raise max tokens, or lower reasoning effort.")
                return text, info
            except urllib.error.HTTPError as exc:
                raw = exc.read().decode("utf-8", "replace")
                last = f"HTTP {exc.code}: {raw[:400]}"
                adapted = self._adapt(payload, raw)
                if adapted is not None:
                    dropped += [k for k in payload if k not in adapted]
                    payload = adapted
                    continue        # retry immediately: the request was wrong, not the server
            except Exception as exc:
                last = f"{type(exc).__name__}: {exc}"
            if attempt < self.retries:
                time.sleep(1.5 * (attempt + 1))
        return "", {"backend": self.name, "model": self.model, "error": last,
                    "dropped_fields": dropped}


class VLLMBackend(Backend):
    name = "vllm"

    def __init__(self, model: str, url: str = "http://127.0.0.1:18011", **kw):
        super().__init__(model, **kw)
        self.url = url.rstrip("/")

    def _url(self):
        return f"{self.url}/v1/chat/completions"

    def _payload(self, parts):
        return {
            "model": self.model,
            "messages": [{"role": "user", "content": parts}],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": 1.0,
            # Qwen3.5 otherwise spends the entire budget inside <think> and returns nothing
            "chat_template_kwargs": {"enable_thinking": False},
        }

    def ready(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.url}/v1/models", timeout=5) as r:
                return r.status == 200
        except Exception:
            return False

    def served_models(self) -> list[str]:
        try:
            with urllib.request.urlopen(f"{self.url}/v1/models", timeout=5) as r:
                return [m["id"] for m in json.loads(r.read())["data"]]
        except Exception:
            return []


class OpenAIBackend(Backend):
    name = "openai"

    # A judge answer is one JSON object -- tens of tokens. Everything else the budget buys is
    # thinking, and a reasoning model that runs out mid-thought returns nothing at all. So the
    # caller's max_tokens is treated as the answer budget and this is added for the reasoning.
    REASONING_HEADROOM = 4096

    def __init__(self, model: str = "gpt-5", api_key: str | None = None,
                 base_url: str = "https://api.openai.com/v1",
                 reasoning_effort: str | None = "low", **kw):
        super().__init__(model, **kw)
        self.reasoning_effort = reasoning_effort
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base = base_url.rstrip("/")
        if not self.api_key:
            # RuntimeError, not SystemExit: the browser UI runs this inside a request handler and
            # SystemExit is a BaseException, so it would kill the thread instead of showing why.
            raise RuntimeError("no OpenAI API key. export OPENAI_API_KEY, or start the lab with "
                               "--openai-key sk-...")

    def _url(self):
        return f"{self.base}/chat/completions"

    def _headers(self):
        return {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}

    def _payload(self, parts):
        p = {
            "model": self.model,
            "messages": [{"role": "user", "content": parts}],
            # the newer models reject `max_tokens`; this name is accepted by both generations
            "max_completion_tokens": self.max_tokens + self.REASONING_HEADROOM,
            # Sent optimistically. The reasoning models accept only the default and answer
            # "does not support 0.0 with this model" -- `_adapt` drops it and retries, which
            # beats maintaining a list of which models those are.
            "temperature": self.temperature,
        }
        if self.reasoning_effort:
            # picking a candidate is a perception task, not a derivation; low effort keeps the
            # thinking from eating the budget. Dropped by `_adapt` on a model that has no such knob.
            p["reasoning_effort"] = self.reasoning_effort
        return p

    def _adapt(self, payload, error_body):
        """Drop whichever optional field this model just refused."""
        low = error_body.lower()
        for field in ("reasoning_effort", "temperature", "top_p"):
            if field in payload and field in low and (
                    "unsupported" in low or "does not support" in low
                    or "only the default" in low):
                out = dict(payload)
                out.pop(field)
                return out
        return None

    def ready(self) -> bool:
        return bool(self.api_key)


def make_backend(spec: str, *, model: str, vllm_url: str, openai_key: str | None = None,
                 **kw) -> Backend:
    if spec == "vllm":
        return VLLMBackend(model, url=vllm_url, **kw)
    if spec == "openai":
        return OpenAIBackend(model, api_key=openai_key, **kw)
    raise RuntimeError(f"unknown backend {spec!r} (expected vllm or openai)")

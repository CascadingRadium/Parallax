"""LlmClient: Qwen3.5-9B (4-bit AWQ) served by vLLM in its own process, reached over its OpenAI-compatible API.

One client serves every LightRAG role (extract, keyword, query, vlm). Nothing is loaded in this process except the model's
tokenizer (CPU, from the pinned snapshot), which LightRAG and the Generator use to count tokens. vLLM batches concurrent
requests on the GPU, so LightRAG may send several at once (`Settings.llm_max_seqs`).
`lightrag_func()` adapts the client to the call LightRAG makes.
"""

from __future__ import annotations

import json
import threading
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import httpx
from huggingface_hub import hf_hub_download
from lightrag.llm._vision_utils import normalize_image_inputs
from lightrag.utils import Tokenizer
from openai import AsyncOpenAI
from tokenizers import Tokenizer as HfTokenizer

from parallax.config import Settings
from parallax.models.pins import revision_of

JSON_INSTRUCTION = "Reply with one valid JSON object only: no prose before or after it and no code fences."


class LlmClient:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._client = AsyncOpenAI(base_url=f"{settings.llm_endpoint}/v1", api_key="EMPTY", timeout=settings.llm_timeout, max_retries=0)
        self._tokenizer: Tokenizer | None = None

    async def agenerate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        history: list[dict] | None = None,
        images: list[tuple[str, str]] | None = None,
        max_new_tokens: int | None = None,
        thinking: bool = False,
        json_mode: bool = False,
    ) -> str:
        """Greedy decoding of one reply. `images` are (mime type, base64) pairs. With json_mode the reply is trimmed to its
        JSON object when one is found. The reply is capped at `Settings.llm_max_new_tokens`, whatever the caller asks for."""
        if json_mode:
            system = f"{system}\n\n{JSON_INSTRUCTION}" if system else JSON_INSTRUCTION
        user: str | list[dict] = prompt
        if images:
            user = [{"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}} for mime, b64 in images] + [
                {"type": "text", "text": prompt}
            ]
        messages = ([{"role": "system", "content": system}] if system else []) + list(history or []) + [{"role": "user", "content": user}]
        response = await self._client.chat.completions.create(
            model=self.settings.llm_served_name,
            messages=messages,
            temperature=0,
            max_tokens=min(max_new_tokens or self.settings.llm_max_new_tokens, self.settings.llm_max_new_tokens),
            extra_body={"chat_template_kwargs": {"enable_thinking": thinking}},
        )  # Qwen thinks by default: off unless asked
        reply = (response.choices[0].message.content or "").strip()
        return extract_json(reply) if json_mode else reply

    async def healthy(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=3, trust_env=False) as client:
                return (await client.get(f"{self.settings.llm_endpoint}/health")).status_code == 200
        except httpx.HTTPError:
            return False

    async def close(self) -> None:
        await self._client.close()

    def lightrag_func(self) -> Callable[..., Any]:
        """The `llm_model_func` / vlm-role function LightRAG calls; accepts its extra keyword arguments."""

        async def func(
            prompt,
            system_prompt=None,
            history_messages=None,
            enable_cot=False,
            stream=False,
            response_format=None,
            image_inputs=None,
            max_tokens=None,
            hashing_kv=None,
            **kwargs,
        ):
            wants_json = bool(response_format) and (
                not isinstance(response_format, dict) or response_format.get("type") in ("json_object", "json_schema")
            )
            images = [(n.mime_type, n.base64_str) for n in normalize_image_inputs(image_inputs)]
            reply = await self.agenerate(
                prompt,
                system=system_prompt,
                history=_text_history(history_messages),
                images=images,
                max_new_tokens=max_tokens,
                json_mode=wants_json,
            )
            return _as_stream(reply) if stream else reply

        return func

    @property
    def tokenizer(self) -> Tokenizer:
        """The model's own tokenizer in LightRAG's `Tokenizer` wrapper (it adds split_by_token_limit and friends)."""
        if self._tokenizer is None:
            s = self.settings
            path = hf_hub_download(s.llm_id, "tokenizer.json", revision=s.llm_revision or revision_of(s.llm_id))
            self._tokenizer = Tokenizer(s.llm_id, QwenTokenizer(Path(path)))
        return self._tokenizer

    def __repr__(self) -> str:
        return f"LlmClient({self.settings.llm_id} at {self.settings.llm_endpoint})"


class QwenTokenizer:
    """LightRAG's TokenizerInterface (encode / decode) over the model's `tokenizer.json`.

    LightRAG calls it from several threads, so calls take a lock. `__deepcopy__` returns self because LightRAG deep-copies
    its fields and a lock cannot be copied.
    """

    def __init__(self, tokenizer_json: Path):
        self._tok = HfTokenizer.from_file(str(tokenizer_json))
        self._lock = threading.Lock()

    def encode(self, content: str) -> list[int]:
        with self._lock:
            return self._tok.encode(content, add_special_tokens=False).ids

    def decode(self, tokens: list[int]) -> str:
        with self._lock:
            return self._tok.decode(tokens)

    def __deepcopy__(self, memo) -> QwenTokenizer:
        return self


def extract_json(text: str) -> str:
    """The first balanced JSON object in `text` (code fences and surrounding prose dropped), else `text` unchanged."""
    start = text.find("{")
    while start != -1:
        try:
            _, end = json.JSONDecoder().raw_decode(text[start:])
            return text[start : start + end]
        except json.JSONDecodeError:
            start = text.find("{", start + 1)
    return text


def _text_history(history: list[dict] | None) -> list[dict]:
    return [{"role": m["role"], "content": m["content"]} for m in history or [] if m.get("content")]


async def _as_stream(reply: str) -> AsyncIterator[str]:
    yield reply

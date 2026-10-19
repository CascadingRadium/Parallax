"""QwenVLM: Qwen3.5-9B (text + vision) loaded 4-bit on the GPU.

One model instance serves every LightRAG role (extract, keyword, query, vlm). Generation is serialized
with a lock, so the roles' separate queues cannot run two generations on the GPU at once.
`lightrag_func()` adapts the model to the call LightRAG makes (see its llm/hf.py for the stock pattern).
"""

from __future__ import annotations

import asyncio
import gc
import io
import json
import re
import threading
from typing import Any, AsyncIterator, Callable

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

from lightrag.llm._vision_utils import normalize_image_inputs
from lightrag.utils import Tokenizer

from parallax.config import Settings
from parallax.models.pins import revision_of

JSON_INSTRUCTION = "Reply with one valid JSON object only: no prose before or after it and no code fences."
_THINK = re.compile(r"<think>.*?</think>", re.S)


class QwenVLM:
    def __init__(self, settings: Settings, max_pixels: int = 1_003_520):
        self.settings = settings
        self.max_pixels = max_pixels          # per-image cap: ~1M pixels is ~1k visual tokens (32x32 px each)
        self.processor = None
        self.model = None
        self._lock = threading.Lock()

    # -- lifecycle ---------------------------------------------------------------------------------------------

    def load(self) -> "QwenVLM":
        """The tokenizer/processor (CPU) and the model (GPU)."""
        return self.load_processor().load_model()

    def load_processor(self) -> "QwenVLM":
        """Only the processor and tokenizer: they live on the CPU, so LightRAG can be built while the GPU belongs to someone else."""
        if self.processor is None:
            s = self.settings
            self.processor = AutoProcessor.from_pretrained(s.llm_id, revision=self._revision(), padding_side="left")
        return self

    def load_model(self) -> "QwenVLM":
        """The weights, onto the GPU. Free them with `free_model()` when another worker needs the GPU."""
        if not torch.cuda.is_available():
            raise RuntimeError("Qwen needs a CUDA GPU and torch sees none (in Docker: run with --gpus all)")
        self.load_processor()
        if self.model is None:
            s = self.settings
            self.model = AutoModelForImageTextToText.from_pretrained(
                s.llm_id, revision=self._revision(), device_map={"": 0}, dtype=torch.bfloat16, quantization_config=self._quant_config())
            self.model.eval()
        return self

    def _revision(self) -> str:
        return self.settings.llm_revision or revision_of(self.settings.llm_id)     # the pinned commit, so a moved `main` cannot change the model

    def free_model(self) -> None:
        """Give the GPU its memory back; the processor stays."""
        with self._lock:                                       # not in the middle of a generation
            self.model = None
        gc.collect()
        torch.cuda.empty_cache()

    def _quant_config(self) -> BitsAndBytesConfig | None:
        quant = self.settings.llm_quant
        if quant == "nf4":
            return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                      bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=["model.visual", "lm_head"])
        if quant == "int8":
            return BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=["model.visual", "lm_head"])
        return None

    def unload(self) -> None:
        self.processor = None
        self.free_model()

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def vram_gib(self) -> float:
        return torch.cuda.memory_allocated() / 2**30

    # -- generation --------------------------------------------------------------------------------------------

    def generate(self, prompt: str, *, system: str | None = None, history: list[dict] | None = None,
                 images: list[Image.Image] | None = None, max_new_tokens: int | None = None,
                 thinking: bool = False, json_mode: bool = False) -> str:
        """Greedy decoding of one reply. With json_mode the reply is trimmed to its JSON object when one is found."""
        assert self.loaded, "call load() first"
        if json_mode:
            system = f"{system}\n\n{JSON_INSTRUCTION}" if system else JSON_INSTRUCTION
        images = [self._fit(im) for im in images or []]
        user = [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]
        messages = ([{"role": "system", "content": system}] if system else []) + list(history or []) \
            + [{"role": "user", "content": user}]
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False,
                                                  enable_thinking=thinking)
        enc = self.processor(text=[text], images=images or None, return_tensors="pt").to(self.model.device)
        try:
            with self._lock, torch.inference_mode():
                out = self.model.generate(**enc, max_new_tokens=max_new_tokens or self.settings.llm_max_new_tokens,
                                          do_sample=False)
        except torch.cuda.OutOfMemoryError:
            del enc
            gc.collect()
            torch.cuda.empty_cache()                               # give the failed call's memory back before the next one
            raise
        reply = self.processor.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        reply = _THINK.sub("", reply).split("</think>")[-1].strip()
        return extract_json(reply) if json_mode else reply

    async def agenerate(self, prompt: str, **kw) -> str:
        return await asyncio.to_thread(self.generate, prompt, **kw)

    def _fit(self, image: Image.Image) -> Image.Image:
        image = image.convert("RGB")
        w, h = image.size
        if w * h > self.max_pixels:
            scale = (self.max_pixels / (w * h)) ** 0.5
            image = image.resize((max(32, int(w * scale)), max(32, int(h * scale))), Image.LANCZOS)
        return image

    # -- LightRAG adapters -------------------------------------------------------------------------------------

    def lightrag_func(self) -> Callable[..., Any]:
        """The `llm_model_func` / vlm-role function LightRAG calls; accepts its extra keyword arguments."""
        async def func(prompt, system_prompt=None, history_messages=None, enable_cot=False, stream=False,
                       response_format=None, image_inputs=None, max_tokens=None, hashing_kv=None, **kwargs):
            wants_json = bool(response_format) and (not isinstance(response_format, dict)
                                                    or response_format.get("type") in ("json_object", "json_schema"))
            images = [Image.open(io.BytesIO(n.raw_bytes)) for n in normalize_image_inputs(image_inputs)]
            reply = await self.agenerate(prompt, system=system_prompt, history=_text_history(history_messages),
                                         images=images, max_new_tokens=max_tokens, json_mode=wants_json)
            return _as_stream(reply) if stream else reply
        return func

    @property
    def tokenizer(self) -> Tokenizer:
        """The model's own tokenizer in LightRAG's `Tokenizer` wrapper (it adds split_by_token_limit and friends)."""
        assert self.processor is not None, "call load() first"
        return Tokenizer(self.settings.llm_id, QwenTokenizer(self.processor.tokenizer))

    def __repr__(self) -> str:
        return f"QwenVLM({self.settings.llm_id}, {self.settings.llm_quant}, {'loaded' if self.loaded else 'not loaded'})"


class QwenTokenizer:
    """LightRAG's TokenizerInterface (encode / decode) over the model's own tokenizer, so nothing is downloaded.

    LightRAG calls it from several threads and HF's Rust tokenizers are not re-entrant, so calls take a lock.
    `__deepcopy__` returns self because LightRAG deep-copies its fields and a lock cannot be copied.
    """

    def __init__(self, tokenizer):
        self._tok = tokenizer
        self._lock = threading.Lock()

    def encode(self, content: str) -> list[int]:
        with self._lock:
            return self._tok.encode(content, add_special_tokens=False)

    def decode(self, tokens: list[int]) -> str:
        with self._lock:
            return self._tok.decode(tokens)

    def __deepcopy__(self, memo) -> "QwenTokenizer":
        return self


def extract_json(text: str) -> str:
    """The first balanced JSON object in `text` (code fences and surrounding prose dropped), else `text` unchanged."""
    start = text.find("{")
    while start != -1:
        try:
            _, end = json.JSONDecoder().raw_decode(text[start:])
            return text[start:start + end]
        except json.JSONDecodeError:
            start = text.find("{", start + 1)
    return text


def _text_history(history: list[dict] | None) -> list[dict]:
    return [{"role": m["role"], "content": m["content"]} for m in history or [] if m.get("content")]


async def _as_stream(reply: str) -> AsyncIterator[str]:
    yield reply

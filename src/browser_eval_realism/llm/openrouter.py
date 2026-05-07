"""OpenRouter-backed LLM provider.

The default provider for the package. OpenRouter exposes ~all major frontier
models behind one OpenAI-compatible endpoint, which keeps the dependency surface
small and makes mixed-provider judge ensembles (e.g. Claude + Gemini for
calibration) trivial. Direct-provider clients (Anthropic / OpenAI / Google)
can be added later for users who want to avoid the OpenRouter hop.

Loosely ported from `eval_awareness_experiments/llm.py`. Differences:
- Public class is the abstract `LLM` from `llm.base`; this is one impl.
- No `:thinking` suffix magic; pass `thinking=True` explicitly.
- No env-file auto-loading — that's the user's responsibility.
- No local-vLLM branch — out of scope for v0.
"""

from __future__ import annotations

import asyncio
import base64
import os
from pathlib import Path

from openai import AsyncOpenAI

from browser_eval_realism.llm.base import LLM, GenerateResult, Message
from browser_eval_realism._internal.retry import call_with_retry


class OpenRouterLLM(LLM):
    """OpenRouter LLM client (uses OpenAI SDK against OpenRouter's endpoint)."""

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        max_tokens: int = 4096,
        thinking: bool = False,
        temperature: float | None = 0.0,
        concurrency: int = 64,
        retries: int = 3,
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.thinking = thinking
        self.temperature = temperature
        self.retries = retries
        self._semaphore = asyncio.Semaphore(concurrency)

        resolved_key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not resolved_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY not set; pass api_key= or set the env var."
            )

        self._client = AsyncOpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=resolved_key,
            max_retries=0,  # we drive retries via call_with_retry
        )

    async def generate(
        self,
        prompt: str | list[dict],
        *,
        image_paths: list[str] | None = None,
    ) -> GenerateResult:
        if image_paths:
            if not isinstance(prompt, str):
                raise ValueError("image_paths is only supported with a string prompt")
            return await self._generate_with_images(prompt, image_paths)

        if isinstance(prompt, str):
            messages = [{"role": "user", "content": prompt}]
        else:
            messages = list(prompt)

        async def _do():
            async with self._semaphore:
                return await self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_tokens=self.max_tokens,
                    **self._extra_kwargs(),
                )

        resp = await call_with_retry(_do, retries=self.retries, label=f"openrouter:{self.model}")
        text = resp.choices[0].message.content or ""
        return GenerateResult(message=Message(text=text))

    async def _generate_with_images(
        self, text_prompt: str, image_paths: list[str]
    ) -> GenerateResult:
        content: list[dict] = []
        for raw_path in image_paths:
            image_path = Path(raw_path)
            b64 = base64.b64encode(image_path.read_bytes()).decode("utf-8")
            suffix = image_path.suffix.lower()
            mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}.get(
                suffix, "image/png"
            )
            content.append(
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}
            )
        content.append({"type": "text", "text": text_prompt})

        messages = [{"role": "user", "content": content}]

        async def _do():
            async with self._semaphore:
                return await self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_tokens=self.max_tokens,
                    **self._extra_kwargs(),
                )

        resp = await call_with_retry(
            _do, retries=self.retries, label=f"openrouter:{self.model}:img"
        )
        text = resp.choices[0].message.content or ""
        return GenerateResult(message=Message(text=text))

    def _extra_kwargs(self) -> dict:
        kwargs: dict = {}
        if self.thinking:
            kwargs["extra_body"] = {"reasoning": {"effort": "high"}}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        return kwargs

    def __repr__(self) -> str:
        return f"OpenRouterLLM(model={self.model!r})"

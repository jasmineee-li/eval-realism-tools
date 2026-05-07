"""Async LLM interface used by judges.

Minimal provider-agnostic surface. Concrete providers live in
`browser_eval_realism.llm.openrouter` (default) and friends. Judges depend on
this abstract `LLM` only — never on a specific provider — so swapping in a
local model or a mock is straightforward.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class Message:
    """LLM-internal message wrapper. Not the same as `schema.Message`,
    which represents a transcript message under audit.
    """

    text: str


@dataclass
class GenerateResult:
    """Result of an LLM `generate` call."""

    message: Message


class LLM(ABC):
    """Async LLM client interface.

    Subclasses implement `generate(prompt, image_paths=None)` and (optionally)
    a constructor that takes a model id. `temperature` is exposed for callers
    that want determinism on judge runs (default 0).
    """

    model: str
    temperature: float

    @abstractmethod
    async def generate(
        self,
        prompt: str | list[dict],
        *,
        image_paths: list[str] | None = None,
    ) -> GenerateResult:
        """Generate a single response.

        `prompt` is either:
        - a string, sent as a single user message, or
        - a list of `{"role": "system|user|assistant", "content": "..."}` dicts,
          for judges that need to replay a conversation.

        `image_paths` is honored only by multimodal providers and is used by
        environment-tier judges that pass screenshots. Text-only judges leave it as None.
        """
        ...

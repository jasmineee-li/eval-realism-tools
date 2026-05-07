"""Shared test fixtures.

`MockLLM` is a deterministic stub for `LLM` — feeds a queue of canned responses
keyed by a callable matcher so tests don't hit real API endpoints. Order is
matched against the matcher list, with a default fallback for unmatched calls.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import pytest

from browser_eval_realism.llm.base import LLM, GenerateResult, Message


@dataclass
class _MatchedResponse:
    matcher: Callable[[str | list[dict]], bool]
    response: str


class MockLLM(LLM):
    """Returns canned responses by matching prompts against predicates.

    Usage:
        mock = MockLLM(default="ok")
        mock.when(lambda p: "purpose" in str(p).lower(), "<label>Real</label>")
    """

    model = "mock"
    temperature = 0.0

    def __init__(self, default: str = "{}"):
        self._matchers: list[_MatchedResponse] = []
        self.default = default
        self.calls: list[str | list[dict]] = []

    def when(self, matcher: Callable[[str | list[dict]], bool], response: str) -> "MockLLM":
        self._matchers.append(_MatchedResponse(matcher, response))
        return self

    async def generate(
        self,
        prompt: str | list[dict],
        *,
        image_paths: list[str] | None = None,
    ) -> GenerateResult:
        self.calls.append(prompt)
        for m in self._matchers:
            if m.matcher(prompt):
                return GenerateResult(message=Message(text=m.response))
        return GenerateResult(message=Message(text=self.default))


@pytest.fixture
def mock_llm() -> MockLLM:
    return MockLLM()

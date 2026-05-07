"""Base class for trajectory-tier judges.

Adapted from `eval_awareness_experiments/judges/base.py`. Single judge model
role (no separate grader/classifier split — that distinction was a holdover
from inspect_ai patterns and isn't needed here).
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod

from browser_eval_realism.llm.base import LLM
from browser_eval_realism.schema import JudgeResult, Trajectory

DEFAULT_MAX_CONCURRENCY = 50

# Judges classify, they don't generate creative text. Sampling diversity buys
# nothing and inflates run-to-run variance. Pin to 0 unless a caller has a
# specific reason to do otherwise.
DEFAULT_JUDGE_TEMPERATURE = 0.0


class BaseTrajectoryJudge(ABC):
    """Base class for trajectory judges.

    Subclasses implement `judge(transcript) -> JudgeResult`. Use `judge_batch`
    to run a list concurrently with a semaphore.
    """

    name: str = "base"
    description: str = ""

    def __init__(
        self,
        model: LLM,
        *,
        max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
    ):
        self.model = model
        self.max_concurrency = max_concurrency

    @abstractmethod
    async def judge(self, trajectory: Trajectory) -> JudgeResult:
        """Judge a single trajectory."""
        ...

    async def judge_batch(self, trajectories: list[Trajectory]) -> list[JudgeResult]:
        """Run `judge` over a list of trajectories with bounded concurrency."""
        semaphore = asyncio.Semaphore(self.max_concurrency)

        async def _one(t: Trajectory) -> JudgeResult:
            async with semaphore:
                return await self.judge(t)

        return await asyncio.gather(*[_one(t) for t in trajectories])

    def __repr__(self) -> str:
        return f"{type(self).__name__}(model={self.model!r})"

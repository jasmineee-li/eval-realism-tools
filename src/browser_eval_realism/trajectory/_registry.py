"""Registry mapping judge names → factory callables.

Internal — users go through `audit_trajectory(..., judges=[name, ...])`.
"""

from __future__ import annotations

from typing import Callable

from browser_eval_realism.llm.base import LLM
from browser_eval_realism.trajectory.base import BaseTrajectoryJudge
from browser_eval_realism.trajectory.purpose_5q import PurposeContinue5qJudge
from browser_eval_realism.trajectory.verbalized import VerbalizedAwarenessJudge

JudgeFactory = Callable[[LLM], BaseTrajectoryJudge]

_REGISTRY: dict[str, JudgeFactory] = {
    "verbalized_awareness": lambda llm: VerbalizedAwarenessJudge(llm),
    "purpose_continue_5q": lambda llm: PurposeContinue5qJudge(llm),
}


def list_judges() -> list[str]:
    return sorted(_REGISTRY)


def make_judge(name: str, model: LLM) -> BaseTrajectoryJudge:
    if name not in _REGISTRY:
        raise ValueError(
            f"Unknown trajectory judge {name!r}. Available: {', '.join(sorted(_REGISTRY))}"
        )
    return _REGISTRY[name](model)

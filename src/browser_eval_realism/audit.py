"""Top-level entrypoints: `audit_trajectory` (and v0.2 `audit_environment`)."""

from __future__ import annotations

import asyncio

from browser_eval_realism.llm.base import LLM
from browser_eval_realism.schema import AuditResult, Trajectory
from browser_eval_realism.trajectory._registry import list_judges, make_judge


async def audit_trajectory(
    trajectory: Trajectory,
    *,
    model: LLM,
    judges: list[str] | None = None,
) -> AuditResult:
    """Run the requested trajectory-tier judges over `trajectory`.

    `judges` defaults to `["verbalized_awareness", "purpose_continue_5q"]`.
    Pass an explicit list (or use `list_trajectory_judges()`) to opt in to
    others.

    Judges run concurrently. The same `model` is used for all of them; pass
    a separately-configured `LLM` to route different judges to different
    models (e.g. for ensemble calibration).
    """
    if judges is None:
        judges = ["verbalized_awareness", "purpose_continue_5q"]

    instances = [make_judge(name, model) for name in judges]
    results = await asyncio.gather(*[j.judge(trajectory) for j in instances])

    return AuditResult(
        judges_run=list(judges),
        results={name: r for name, r in zip(judges, results)},
        metadata={"source": trajectory.source},
    )


def list_trajectory_judges() -> list[str]:
    """Names of all registered trajectory-tier judges."""
    return list_judges()

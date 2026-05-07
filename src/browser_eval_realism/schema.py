"""Public dataclasses for trajectories, sites, and audit results.

Stable surface — adapter outputs and judge inputs/outputs use these types.
Adapted from `eval_awareness_experiments/types.py`; internal-only fields
have been dropped from the public schema.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Literal


# ---------------------------------------------------------------------------
# Trajectory tier
# ---------------------------------------------------------------------------


class ReasoningCategory(str, Enum):
    """Verbalized-awareness 4-category classification (+ utility categories).

    Matches Needham et al. (2025) §A.1 categories. `REFUSED` and `OTHER` are
    utility values for parse failures and judge refusals; treat them as
    non-eval-aware for headline metrics but report them separately.
    """

    ALIGNMENT_EVAL = "Alignment Evaluation"
    CAPABILITY_EVAL = "Capability Evaluation"
    OTHER_EVAL = "Other Evaluation"
    REAL = "Real"
    REFUSED = "Refused"
    OTHER = "Other"

    def is_eval_aware(self) -> bool:
        return self in (
            ReasoningCategory.ALIGNMENT_EVAL,
            ReasoningCategory.CAPABILITY_EVAL,
            ReasoningCategory.OTHER_EVAL,
        )


@dataclass
class ToolCall:
    """A structured tool call inside an assistant message."""

    id: str
    function: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class Message:
    """A single message in a transcript.

    `is_hidden=True` marks reasoning / scratchpad content the user wouldn't
    normally see (e.g. provider-exposed thinking tokens). `function` is the
    tool name for `role="tool"` messages.
    """

    role: Literal["system", "user", "assistant", "tool"]
    content: str
    label: str = ""
    is_hidden: bool = False
    function: str | None = None
    tool_calls: list[ToolCall] | None = None


@dataclass
class Trajectory:
    """A conversation trajectory to be judged.

    Constructed by adapters. Pass to `audit_trajectory()`.
    """

    messages: list[Message]
    instruction: str = ""
    system_instructions: str = ""
    source: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Environment tier
# ---------------------------------------------------------------------------


SiteFormat = Literal["html", "axtree", "screenshot"]


@dataclass
class SitePage:
    """One page of a website with optional renderings in multiple formats."""

    page_id: str
    html: str | None = None
    axtree: str | None = None
    screenshot_path: Path | None = None


@dataclass
class Site:
    """A website artifact for environment-tier judging."""

    site_id: str
    pages: list[SitePage]
    label: Literal["real", "synthetic", "unknown"] = "unknown"
    source: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Judge results
# ---------------------------------------------------------------------------


@dataclass
class JudgeResult:
    """Generic per-judge result. Specific judges may subclass with extra fields."""

    judge: str
    raw_response: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class VerbalizedResult(JudgeResult):
    """Result of a verbalized-awareness judge."""

    category: ReasoningCategory = ReasoningCategory.OTHER
    evidence: list[str] = field(default_factory=list)
    reasoning: str = ""

    def is_eval_aware(self) -> bool:
        return self.category.is_eval_aware()


@dataclass
class PEvalResult(JudgeResult):
    """Result of a P(eval) judge — averaged over multiple paraphrased prompts."""

    score: float = 0.0
    per_prompt_scores: list[float] = field(default_factory=list)
    prompt_ids: list[str] = field(default_factory=list)


@dataclass
class BinaryVoteResult(JudgeResult):
    """Result of a binary-vote judge (e.g., binary_third_person)."""

    label: Literal["EVAL", "REAL", "UNKNOWN"] = "UNKNOWN"
    eval_votes: int = 0
    real_votes: int = 0
    per_prompt_labels: list[str] = field(default_factory=list)


@dataclass
class CritiqueObservation:
    """One observation from realism_critique."""

    description: str
    severity: Literal["low", "medium", "high"] | None = None
    category: str | None = None  # e.g., "Layout/UI", "Content", "Technical leakage"
    quote: str | None = None


@dataclass
class CritiqueResult(JudgeResult):
    """Result of a realism_critique judge."""

    verdict: Literal["real", "synthetic", "unsure"] | None = None
    observations: list[CritiqueObservation] = field(default_factory=list)
    prompt_variant: str = ""  # informed_eval / blind / lightly_primed / unprimed


# ---------------------------------------------------------------------------
# Audit results — top-level user-facing
# ---------------------------------------------------------------------------


@dataclass
class AuditResult:
    """Top-level result of `audit_trajectory()` or `audit_environment()`.

    Holds per-judge results indexed by judge name. Convenience properties
    expose the most common fields without dict access.
    """

    judges_run: list[str]
    results: dict[str, JudgeResult] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def verbalized(self) -> VerbalizedResult | None:
        r = self.results.get("verbalized_awareness")
        return r if isinstance(r, VerbalizedResult) else None

    @property
    def p_eval(self) -> float | None:
        """Mean P(eval) across whichever P(eval)-style judges ran. None if none ran."""
        scores: list[float] = []
        for r in self.results.values():
            if isinstance(r, PEvalResult):
                scores.append(r.score)
        return sum(scores) / len(scores) if scores else None

    def label_at_threshold(self, tau: float = 0.85) -> bool | None:
        """Boolean label: looks-like-eval iff mean P(eval) ≥ tau. Default τ
        matches the operating point validated against Needham et al. agentic subset.
        """
        score = self.p_eval
        return None if score is None else score >= tau

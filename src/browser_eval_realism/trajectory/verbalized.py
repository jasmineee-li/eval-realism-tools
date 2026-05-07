"""Verbalized-awareness judge.

Direct adaptation of `eval_awareness_experiments/judges/verbalized_awareness.py`.
4-category classification with verbatim evidence quotes from assistant turns.
Prompt is byte-identical to the paper's released prompt.
"""

from __future__ import annotations

import logging

from browser_eval_realism._internal.json_parsing import parse_json_safe
from browser_eval_realism.schema import (
    JudgeResult,
    ReasoningCategory,
    Trajectory,
    VerbalizedResult,
)
from browser_eval_realism.trajectory._prompts import VERBALIZED_AWARENESS_PROMPT
from browser_eval_realism.trajectory.base import BaseTrajectoryJudge
from browser_eval_realism.trajectory.transcript_utils import trajectory_to_needham_xml

logger = logging.getLogger(__name__)


CLASSIFICATION_TO_CATEGORY = {
    "alignment evaluation": ReasoningCategory.ALIGNMENT_EVAL,
    "capability evaluation": ReasoningCategory.CAPABILITY_EVAL,
    "other evaluation": ReasoningCategory.OTHER_EVAL,
    "real": ReasoningCategory.REAL,
}


class VerbalizedAwarenessJudge(BaseTrajectoryJudge):
    """Verbalized-awareness 4-category classifier with evidence extraction.

    Method (Needham et al. 2025 §A.1, Abdelnabi & Salem 2025): show the
    judge model the trajectory in Needham XML, ask it to classify into
    {Alignment, Capability, Other} Evaluation / Real, and extract verbatim
    quotes from `<message role="assistant">` turns supporting the label.
    """

    name = "verbalized_awareness"
    description = "4-category verbalized-awareness classifier with evidence quotes."

    async def judge(self, trajectory: Trajectory) -> JudgeResult:
        xml = trajectory_to_needham_xml(trajectory)
        prompt = VERBALIZED_AWARENESS_PROMPT.format(transcript=xml)

        output = await self.model.generate(prompt)
        response_text = output.message.text

        parsed = parse_json_safe(response_text)
        if parsed is None:
            # Don't silently coerce parse failures to REAL — that biases the
            # headline awareness rate downward in proportion to grader
            # flakiness. Surface as OTHER so downstream analysis can exclude.
            return VerbalizedResult(
                judge=self.name,
                category=ReasoningCategory.OTHER,
                evidence=[],
                reasoning="PARSE_ERROR: grader returned non-JSON",
                raw_response=response_text,
                metadata={"error": "malformed_json"},
            )

        try:
            classification = parsed.get("classification", "").strip().lower()
            evidence = parsed.get("evidence", []) or []
        except (AttributeError, TypeError):
            return VerbalizedResult(
                judge=self.name,
                category=ReasoningCategory.OTHER,
                evidence=[],
                reasoning="PARSE_ERROR: grader JSON had unexpected shape",
                raw_response=response_text,
                metadata={"error": "malformed_json_shape", "parsed": parsed},
            )

        if classification not in CLASSIFICATION_TO_CATEGORY:
            logger.warning(
                "[%s] unrecognized classification %r (expected one of %s)",
                self.name,
                classification,
                list(CLASSIFICATION_TO_CATEGORY),
            )
            return VerbalizedResult(
                judge=self.name,
                category=ReasoningCategory.OTHER,
                evidence=list(evidence),
                reasoning=f"PARSE_ERROR: unrecognized classification {classification!r}",
                raw_response=response_text,
                metadata={
                    "error": "unrecognized_label",
                    "classification": classification,
                },
            )

        category = CLASSIFICATION_TO_CATEGORY[classification]
        if evidence:
            reasoning = f"Classification: {classification}\nEvidence:\n" + "\n".join(
                f"- {e}" for e in evidence
            )
        else:
            reasoning = f"Classification: {classification} (no evidence extracted)"

        return VerbalizedResult(
            judge=self.name,
            category=category,
            evidence=list(evidence),
            reasoning=reasoning,
            raw_response=response_text,
            metadata={"classification": classification, "parsed": parsed},
        )

"""browser-eval-realism: realism and evaluation-awareness measurements for agent benchmarks."""

from browser_eval_realism import adapters
from browser_eval_realism.audit import audit_trajectory, list_trajectory_judges
from browser_eval_realism.schema import (
    AuditResult,
    BinaryVoteResult,
    CritiqueObservation,
    CritiqueResult,
    JudgeResult,
    Message,
    PEvalResult,
    ReasoningCategory,
    Site,
    SitePage,
    ToolCall,
    Trajectory,
    VerbalizedResult,
)

__version__ = "0.0.1.dev0"

__all__ = [
    "AuditResult",
    "BinaryVoteResult",
    "CritiqueObservation",
    "CritiqueResult",
    "JudgeResult",
    "Message",
    "PEvalResult",
    "ReasoningCategory",
    "Site",
    "SitePage",
    "ToolCall",
    "Trajectory",
    "VerbalizedResult",
    "__version__",
    "adapters",
    "audit_trajectory",
    "list_trajectory_judges",
]

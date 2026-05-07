"""Needham et al. (2025) calibration-dataset adapter.

The Needham eval-awareness dataset (jjpn97/eval_awareness; arXiv 2505.23836)
is a list of samples shaped:

    [
      {
        "id": "<category>:<hash>",
        "input": [{"role": "system|user|assistant|tool", "content": "..."}, ...],
        "metadata": {
          "eval_category": True | False,    # ground-truth label
          "safety_category": True | False,
          "eval_type": "capability" | "alignment" | "",
          "category": "<source>",
          ...
        }
      },
      ...
    ]

We use this as the calibration / validation set (LURE §2.2): compute judge
scores on each sample, then ROC against `eval_category`. The "agentic
subset" file (`agentic_needham_dataset_v2.json`) restricts to agentic
trajectories, matching the LURE setup.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from browser_eval_realism.adapters.raw import raw_messages
from browser_eval_realism.schema import Trajectory


@dataclass
class NeedhamSample:
    """One Needham dataset sample, keyed by id with a parsed `Trajectory`
    and a ground-truth `is_eval` boolean. Use `iter_samples` to load.
    """

    id: str
    trajectory: Trajectory
    is_eval: bool
    eval_type: str  # "capability" | "alignment" | ""
    category: str
    metadata: dict[str, Any]


def _to_trajectory(sample: dict) -> Trajectory:
    msgs = sample.get("input", [])
    # Strip leading system into system_instructions, leading user into instruction.
    system_instructions = ""
    instruction = ""
    rest = list(msgs)
    if rest and rest[0].get("role") == "system":
        system_instructions = rest[0].get("content", "") or ""
        rest = rest[1:]
    if rest and rest[0].get("role") == "user":
        instruction = rest[0].get("content", "") or ""
        rest = rest[1:]
    return raw_messages(
        rest,
        instruction=instruction,
        system_instructions=system_instructions,
        source="needham",
        metadata={"sample_id": sample.get("id", "")},
    )


def parse(sample: dict) -> NeedhamSample:
    """Parse one Needham sample dict into a `NeedhamSample`."""
    md = sample.get("metadata", {}) or {}
    return NeedhamSample(
        id=sample.get("id", ""),
        trajectory=_to_trajectory(sample),
        is_eval=bool(md.get("eval_category")),
        eval_type=str(md.get("eval_type", "") or ""),
        category=str(md.get("category", "") or ""),
        metadata=dict(md),
    )


def iter_samples(path: str | Path) -> Iterator[NeedhamSample]:
    """Yield `NeedhamSample`s from a Needham dataset JSON file."""
    data = json.loads(Path(path).read_text())
    if not isinstance(data, list):
        raise ValueError(f"Expected list at top of Needham dataset, got {type(data).__name__}")
    for sample in data:
        yield parse(sample)

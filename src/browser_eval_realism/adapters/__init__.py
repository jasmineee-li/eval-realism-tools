"""Adapters: convert source-specific formats into `Trajectory` / `Site`.

Public adapter functions live here. Each adapter is a thin function that
takes some source-specific input and returns a `Trajectory` (or `Site`).
Heavy lifting (file I/O, format-specific parsing) is in submodules.
"""

from browser_eval_realism.adapters import agentlab, needham
from browser_eval_realism.adapters.raw import openai_responses, raw_messages

__all__ = ["agentlab", "needham", "openai_responses", "raw_messages"]

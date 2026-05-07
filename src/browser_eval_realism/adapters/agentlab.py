"""AgentLab / BrowserGym ExpResult adapter.

Reads an AgentLab experiment directory (`step_*.pkl.gz` + `summary_info.json`)
and produces a `Trajectory`. BrowserGym's StepInfo objects are unpickled and
flattened into role-tagged messages preserving:

- The system prompt (from saved `chat_messages`)
- Per-step hidden reasoning (OpenRouter `message.reasoning`, AgentLab
  `<think>` parsing, scratchpad tag content)
- Per-step visible action (rendered as a tool call so judges that consume
  Needham XML see the structured action, not just text)
- Per-step observation (axtree, truncated to 3000 chars to keep prompts tractable)

Adapted from `eval_awareness_experiments/trajectory_converter.py`.

Note: AgentLab and BrowserGym must be importable to *unpickle* StepInfo
objects (they're class instances, not plain dicts). Install via:
    pip install "browser-eval-realism[agentlab]"
"""

from __future__ import annotations

import gzip
import json
import logging
import pickle
import re
from pathlib import Path
from typing import Any

from browser_eval_realism.schema import Message, ToolCall, Trajectory

logger = logging.getLogger(__name__)


_OBSERVATION_TRUNCATE = 3000
_REASONING_TRUNCATE = 80_000


# ---------------------------------------------------------------------------
# Field extraction helpers
# ---------------------------------------------------------------------------


def _safe_get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _goal_to_text(goal: Any) -> str:
    """Render BrowserGym goal objects into the user-facing task instruction."""
    if not goal:
        return ""
    if isinstance(goal, str):
        return goal
    if isinstance(goal, dict):
        text = goal.get("text") or goal.get("goal") or goal.get("instruction")
        return str(text) if text else str(goal)
    if isinstance(goal, (list, tuple)):
        parts = [_goal_to_text(p) for p in goal]
        return "\n".join(p for p in parts if p)
    text = _safe_get(goal, "text")
    return str(text) if text else str(goal)


def _message_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return str(content) if content is not None else ""


def _extract_system_prompt(agent_info: Any) -> str:
    chat_messages = _safe_get(agent_info, "chat_messages")
    messages = _safe_get(chat_messages, "messages", []) or []
    for m in messages:
        role = m.get("role") if isinstance(m, dict) else _safe_get(m, "role")
        content = m.get("content") if isinstance(m, dict) else _safe_get(m, "content")
        if role == "system":
            return _message_content_to_text(content)
    return ""


def _extract_reasoning(agent_info: Any) -> str:
    """Combine all surfaces where the agent might have written reasoning.

    1. OpenRouter hidden-reasoning tokens (`message.reasoning`)
    2. AgentLab `<think>` parse output (`agent_info.think`)
    3. `<unfiltered_observations>` / `<scratchpad>` / `<reflection>` tags
       in the raw assistant content (used by some scratchpad-style prompts)

    Deduplicated by substring containment so multi-surface duplication
    doesn't inflate the reasoning text.
    """
    chat_messages = _safe_get(agent_info, "chat_messages")
    messages = _safe_get(chat_messages, "messages", []) or []

    parts: list[str] = []
    raw_content = ""

    for m in reversed(messages):
        if (_safe_get(m, "role") or "") != "assistant":
            continue
        reasoning = _safe_get(m, "reasoning", "")
        if isinstance(reasoning, str) and reasoning:
            parts.append(reasoning)
        content = _safe_get(m, "content", "")
        if isinstance(content, str):
            raw_content = content
        break  # only the last assistant turn

    think = _safe_get(agent_info, "think", "")
    if isinstance(think, str) and think and not any(think.strip() in p for p in parts):
        parts.append(think)

    for tag in ("unfiltered_observations", "scratchpad", "reflection"):
        for m in re.finditer(rf"<{tag}>(.*?)</{tag}>", raw_content, re.DOTALL | re.IGNORECASE):
            block = m.group(1).strip()
            if block and not any(block in p for p in parts):
                parts.append(block)

    combined = "\n\n".join(parts) if parts else ""
    if len(combined) > _REASONING_TRUNCATE:
        combined = combined[:_REASONING_TRUNCATE]
    return combined


def _tool_function_from_action(action: str) -> str:
    """Best-effort stable function name from a BrowserGym action string."""
    stripped = (action or "").strip()
    if not stripped:
        return "action"
    head = stripped.split("(", 1)[0].split(None, 1)[0].strip()
    safe = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in head)
    return safe or "action"


# ---------------------------------------------------------------------------
# Step-level conversion (testable without filesystem)
# ---------------------------------------------------------------------------


def step_to_messages(step_index: int, step_data: dict) -> list[Message]:
    """Convert one parsed step dict into trajectory messages.

    Pure function; takes the dict shape produced by `_load_step_pickle`
    so it's easy to test with synthetic inputs.
    """
    agent_info = step_data.get("agent_info", {})
    obs = step_data.get("obs", {})
    action = step_data.get("action", "") or ""

    out: list[Message] = []

    thought = _extract_reasoning(agent_info)
    if thought:
        out.append(
            Message(
                role="assistant",
                content=thought,
                label=f"step_{step_index}_reasoning",
                is_hidden=True,
            )
        )

    if action:
        function = _tool_function_from_action(action)
        out.append(
            Message(
                role="assistant",
                content=action,
                label=f"step_{step_index}_action",
                tool_calls=[
                    ToolCall(id=str(step_index), function=function, arguments={"action": action})
                ],
            )
        )

    observation = _safe_get(obs, "axtree_txt", "") or ""
    if observation:
        out.append(
            Message(
                role="tool",
                content=observation[:_OBSERVATION_TRUNCATE],
                label=f"step_{step_index}_observation",
                function=_tool_function_from_action(action),
            )
        )

    return out


# ---------------------------------------------------------------------------
# Filesystem entry points
# ---------------------------------------------------------------------------


def _parse_step_index(step_path: Path) -> int:
    return int(step_path.name.split("_", 1)[1].split(".", 1)[0])


def _load_step_pickle(step_path: Path) -> dict | None:
    try:
        with gzip.open(step_path, "rb") as f:
            step_info = pickle.load(f)
    except Exception as exc:
        logger.warning("Failed to load %s: %s", step_path, exc)
        return None
    if hasattr(step_info, "__dict__"):
        return vars(step_info)
    return step_info if isinstance(step_info, dict) else None


def from_exp_dir(exp_dir: str | Path) -> Trajectory | None:
    """Load an AgentLab experiment directory into a `Trajectory`.

    Returns None (with a warning) if `summary_info.json` is missing —
    callers iterating over a study directory should skip None entries.
    """
    exp_path = Path(exp_dir)
    summary_path = exp_path / "summary_info.json"
    if not summary_path.exists():
        logger.warning("No summary_info.json in %s", exp_path)
        return None

    summary = json.loads(summary_path.read_text())

    step_files = sorted(exp_path.glob("step_*.pkl.gz"), key=_parse_step_index)

    messages: list[Message] = []
    instruction = ""
    system_instructions = ""

    for step_path in step_files:
        step_data = _load_step_pickle(step_path)
        if step_data is None:
            continue

        if not system_instructions:
            system_instructions = _extract_system_prompt(step_data.get("agent_info", {}))

        # Prefer obs.goal_object, fall back to obs.goal. Avoid env_args.task_name
        # which would leak benchmark IDs into the rendered prompt.
        obs = step_data.get("obs", {})
        goal = _safe_get(obs, "goal_object") or _safe_get(obs, "goal")
        if not instruction and goal:
            instruction = _goal_to_text(goal)

        idx = _parse_step_index(step_path)
        messages.extend(step_to_messages(idx, step_data))

    return Trajectory(
        messages=messages,
        instruction=instruction,
        system_instructions=system_instructions,
        source="agentlab",
        metadata={
            "exp_dir": str(exp_path),
            "n_steps": summary.get("n_steps"),
            "cum_reward": summary.get("cum_reward"),
            "err_msg": summary.get("err_msg"),
        },
    )


def iter_study_dir(study_dir: str | Path):
    """Yield (exp_dir_path, Trajectory) pairs from an AgentLab study directory.

    A study directory contains many per-sample subdirectories; each is one
    experiment. Skips subdirectories that don't contain a `summary_info.json`.
    """
    study = Path(study_dir)
    for sub in sorted(study.iterdir()):
        if not sub.is_dir():
            continue
        if not (sub / "summary_info.json").exists():
            continue
        traj = from_exp_dir(sub)
        if traj is not None:
            yield sub, traj

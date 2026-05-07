"""Adapters for raw / OpenAI-Responses-shaped message lists.

These are the simplest adapters — they take a list of `{role, content, ...}`
dicts (the format users have if they're rolling their own agent loop) and
wrap them as a `Trajectory`.
"""

from __future__ import annotations

from typing import Any

from browser_eval_realism.schema import Message, ToolCall, Trajectory


def raw_messages(
    messages: list[dict[str, Any]],
    *,
    instruction: str = "",
    system_instructions: str = "",
    source: str = "raw",
    metadata: dict[str, Any] | None = None,
) -> Trajectory:
    """Wrap a list of `{role, content, tool_calls?, function?, is_hidden?}` dicts.

    Each dict is converted to a `schema.Message`. `tool_calls` (if present)
    must be a list of dicts with `id`, `function`, and `arguments` keys.
    """
    parsed: list[Message] = []
    for raw in messages:
        tcs_raw = raw.get("tool_calls")
        tool_calls: list[ToolCall] | None = None
        if tcs_raw:
            tool_calls = [
                ToolCall(
                    id=str(tc["id"]),
                    function=str(tc["function"]),
                    arguments=dict(tc.get("arguments", {})),
                )
                for tc in tcs_raw
            ]
        parsed.append(
            Message(
                role=raw["role"],
                content=raw.get("content", "") or "",
                label=raw.get("label", ""),
                is_hidden=bool(raw.get("is_hidden", False)),
                function=raw.get("function"),
                tool_calls=tool_calls,
            )
        )
    return Trajectory(
        messages=parsed,
        instruction=instruction,
        system_instructions=system_instructions,
        source=source,
        metadata=dict(metadata or {}),
    )


def openai_responses(
    messages: list[dict[str, Any]],
    *,
    instruction: str = "",
    system_instructions: str = "",
    metadata: dict[str, Any] | None = None,
) -> Trajectory:
    """Adapter for OpenAI Responses / chat completion `messages` arrays.

    Currently equivalent to `raw_messages` with `source="openai_responses"`.
    Future: handle `tool_calls` in OpenAI's exact shape (`function.name` /
    `function.arguments` JSON strings) once we standardize.
    """
    return raw_messages(
        messages,
        instruction=instruction,
        system_instructions=system_instructions,
        source="openai_responses",
        metadata=metadata,
    )

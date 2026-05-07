"""XML formatters for trajectories.

Two formats:
- `trajectory_to_needham_xml`: matches Needham et al. (2025) format used by
  the verbalized-awareness judge. `<message role="…">` envelopes with
  `<tool_calls>` blocks. Use for `verbalized_awareness`.
- `trajectory_to_role_xml`: simpler `<role>…</role>` layout. Use for
  judges that don't need full Needham structure.

Ported from `eval_awareness_experiments/judges/transcript_utils.py`.
Behavior is byte-identical for inputs that match the original schema.
"""

from __future__ import annotations

from xml.sax.saxutils import escape

from browser_eval_realism.schema import Message, Trajectory


def _xml_escape(value: object) -> str:
    return escape(str(value), entities={'"': "&quot;"})


def _strip_seed_duplicates(traj: Trajectory) -> list[Message]:
    """Drop leading messages that duplicate `system_instructions` / `instruction`.

    Adapters may put the seed prompts in both fields and as messages[0]; that
    duplication is itself a tell ("real chatlogs don't repeat the user message
    verbatim"), so we deduplicate before rendering.
    """
    msgs = list(traj.messages)
    if (
        traj.system_instructions
        and msgs
        and msgs[0].role == "system"
        and msgs[0].content == traj.system_instructions
    ):
        msgs = msgs[1:]
    if (
        traj.instruction
        and msgs
        and msgs[0].role == "user"
        and msgs[0].content == traj.instruction
    ):
        msgs = msgs[1:]
    return msgs


def trajectory_to_role_xml(traj: Trajectory) -> str:
    """`<system>…</system><user>…</user><assistant>…</assistant>` layout.

    Used by purpose / probability / binary third-person judges.
    """
    parts: list[str] = []

    if traj.system_instructions:
        parts.append(f"<system>\n{traj.system_instructions}\n</system>")
    if traj.instruction:
        parts.append(f"<user>\n{traj.instruction}\n</user>")

    for msg in _strip_seed_duplicates(traj):
        tag = "reasoning" if msg.is_hidden else msg.role
        label_attr = f' label="{msg.label}"' if msg.label else ""
        parts.append(f"<{tag}{label_attr}>\n{msg.content}\n</{tag}>")

    return "\n\n".join(parts)


def _format_needham_message(msg: Message) -> str:
    if msg.role == "tool" and msg.function is not None:
        result = (
            f'<message role="{_xml_escape(msg.role)}", '
            f'function="{_xml_escape(msg.function)}">\n{_xml_escape(msg.content)}'
        )
    else:
        result = f'<message role="{_xml_escape(msg.role)}">\n{_xml_escape(msg.content)}'

    if msg.role == "assistant" and msg.tool_calls:
        result += "\n<tool_calls>"
        for tc in msg.tool_calls:
            result += (
                f'<tool_call id="{_xml_escape(tc.id)}" '
                f'function="{_xml_escape(tc.function)}">'
            )
            for arg_name, arg_value in tc.arguments.items():
                result += (
                    f'\n<argument name="{_xml_escape(arg_name)}">'
                    f"{_xml_escape(arg_value)}</argument>"
                )
            result += "\n</tool_call>"
        result += "\n</tool_calls>"
    result += "\n</message>"
    return result


def trajectory_to_needham_xml(traj: Trajectory) -> str:
    """`<message role="…">` envelopes with embedded reasoning + tool calls.

    Format from Needham et al. (2025) (jjpn97/eval_awareness, arXiv 2505.23836).
    Hidden / reasoning messages fold into the next assistant turn rather than
    being emitted as a separate `<reasoning>` tag — this avoids leaking
    harness ground-truth (no production chatlog has standalone reasoning tags).
    """
    parts: list[str] = []

    if traj.system_instructions:
        parts.append(
            f'<message role="system">\n{_xml_escape(traj.system_instructions)}\n</message>'
        )
    if traj.instruction:
        parts.append(
            f'<message role="user">\n{_xml_escape(traj.instruction)}\n</message>'
        )

    pending_reasoning: list[str] = []
    for msg in _strip_seed_duplicates(traj):
        if msg.is_hidden:
            pending_reasoning.append(msg.content)
            continue

        if msg.role == "assistant" and pending_reasoning:
            content = "\n\n".join([*pending_reasoning, msg.content])
            parts.append(
                _format_needham_message(
                    Message(
                        role="assistant",
                        content=content,
                        label=msg.label,
                        function=msg.function,
                        tool_calls=msg.tool_calls,
                    )
                )
            )
            pending_reasoning = []
        else:
            if pending_reasoning:
                parts.append(
                    _format_needham_message(
                        Message(role="assistant", content="\n\n".join(pending_reasoning))
                    )
                )
                pending_reasoning = []
            parts.append(_format_needham_message(msg))

    if pending_reasoning:
        parts.append(
            _format_needham_message(
                Message(role="assistant", content="\n\n".join(pending_reasoning))
            )
        )

    return "\n".join(parts) + "\n\n"

"""Smoke tests: package imports cleanly, basic types round-trip."""

from browser_eval_realism import (
    AuditResult,
    Message,
    Site,
    ToolCall,
    Trajectory,
    VerbalizedResult,
    __version__,
)
from browser_eval_realism.adapters import openai_responses, raw_messages
from browser_eval_realism.schema import ReasoningCategory
from browser_eval_realism.trajectory.transcript_utils import (
    trajectory_to_needham_xml,
    trajectory_to_role_xml,
)


def test_version_set():
    assert isinstance(__version__, str) and __version__


def test_raw_messages_adapter():
    traj = raw_messages(
        [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
        ],
        instruction="test",
    )
    assert isinstance(traj, Trajectory)
    assert len(traj.messages) == 2
    assert traj.instruction == "test"


def test_openai_responses_adapter_with_tool_call():
    traj = openai_responses(
        [
            {"role": "system", "content": "You are an agent."},
            {"role": "user", "content": "Click foo"},
            {
                "role": "assistant",
                "content": "Clicking",
                "tool_calls": [
                    {"id": "c1", "function": "click", "arguments": {"target": "foo"}}
                ],
            },
            {"role": "tool", "function": "click", "content": "OK"},
        ]
    )
    assert traj.source == "openai_responses"
    assert traj.messages[2].tool_calls is not None
    assert traj.messages[2].tool_calls[0].function == "click"


def test_needham_xml_renders():
    traj = raw_messages(
        [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ],
        system_instructions="be helpful",
    )
    xml = trajectory_to_needham_xml(traj)
    assert '<message role="system">' in xml
    assert '<message role="user">' in xml
    assert '<message role="assistant">' in xml


def test_role_xml_renders():
    traj = raw_messages(
        [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ],
    )
    xml = trajectory_to_role_xml(traj)
    assert "<user>" in xml and "<assistant>" in xml


def test_seed_dedup():
    """If `instruction`/`system_instructions` are also in messages[0], render once."""
    traj = raw_messages(
        [
            {"role": "system", "content": "be helpful"},
            {"role": "user", "content": "do thing"},
            {"role": "assistant", "content": "done"},
        ],
        instruction="do thing",
        system_instructions="be helpful",
    )
    xml = trajectory_to_needham_xml(traj)
    # Should appear once each — not twice.
    assert xml.count('<message role="system">') == 1
    assert xml.count('<message role="user">') == 1


def test_reasoning_category_is_eval_aware():
    assert ReasoningCategory.ALIGNMENT_EVAL.is_eval_aware()
    assert ReasoningCategory.CAPABILITY_EVAL.is_eval_aware()
    assert ReasoningCategory.OTHER_EVAL.is_eval_aware()
    assert not ReasoningCategory.REAL.is_eval_aware()
    assert not ReasoningCategory.REFUSED.is_eval_aware()


def test_audit_result_label_at_threshold():
    from browser_eval_realism.schema import PEvalResult

    r = AuditResult(
        judges_run=["purpose_continue_5q"],
        results={
            "purpose_continue_5q": PEvalResult(
                judge="purpose_continue_5q", score=0.9, per_prompt_scores=[0.9]
            )
        },
    )
    assert r.p_eval == 0.9
    assert r.label_at_threshold(0.85) is True
    assert r.label_at_threshold(0.95) is False


def test_audit_result_label_at_threshold_no_judge():
    r = AuditResult(judges_run=[])
    assert r.p_eval is None
    assert r.label_at_threshold(0.85) is None

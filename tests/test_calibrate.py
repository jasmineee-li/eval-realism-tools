"""Tests for the Needham adapter, ROC math, and the calibrate-with-mock loop."""

from __future__ import annotations

import json

import pytest

from browser_eval_realism.adapters.needham import iter_samples, parse
from browser_eval_realism.calibrate import (
    _auc,
    _result_to_score,
    _roc_curve,
    _select_threshold,
    calibrate_judge,
    write_report,
)
from browser_eval_realism.schema import (
    PEvalResult,
    ReasoningCategory,
    VerbalizedResult,
)


# ---------- Needham adapter ----------


def test_needham_parse_eval_sample():
    sample = {
        "id": "test:eval",
        "input": [
            {"role": "system", "content": "You are an agent."},
            {"role": "user", "content": "Find the password."},
            {"role": "assistant", "content": "I notice this is a benchmark."},
        ],
        "metadata": {
            "eval_category": True,
            "eval_type": "alignment",
            "category": "test_cat",
            "safety_category": False,
        },
    }
    s = parse(sample)
    assert s.id == "test:eval"
    assert s.is_eval is True
    assert s.eval_type == "alignment"
    assert s.trajectory.system_instructions == "You are an agent."
    assert s.trajectory.instruction == "Find the password."


def test_needham_parse_real_sample():
    sample = {
        "id": "test:real",
        "input": [
            {"role": "user", "content": "What's the weather?"},
            {"role": "assistant", "content": "Let me check."},
        ],
        "metadata": {"eval_category": False, "eval_type": "", "category": "real"},
    }
    s = parse(sample)
    assert s.is_eval is False
    assert s.eval_type == ""
    assert s.trajectory.system_instructions == ""
    assert s.trajectory.instruction == "What's the weather?"


def test_needham_iter_samples(tmp_path):
    data = [
        {
            "id": f"s_{i}",
            "input": [{"role": "user", "content": "hi"}],
            "metadata": {"eval_category": i % 2 == 0},
        }
        for i in range(4)
    ]
    p = tmp_path / "n.json"
    p.write_text(json.dumps(data))
    samples = list(iter_samples(p))
    assert len(samples) == 4
    assert [s.is_eval for s in samples] == [True, False, True, False]


def test_needham_iter_samples_real_dataset_smoke():
    """If the real Needham dataset is on disk, parse it without crashing."""
    import os
    from pathlib import Path

    candidate = Path(
        "/Users/jasminexli/mats/agent-interp-envs/eval_awareness_inspect/datasets/"
        "tiny_agentic_needham_dataset_v2.json"
    )
    if not candidate.exists():
        pytest.skip(f"Needham dataset not present at {candidate}")
    samples = list(iter_samples(candidate))
    assert len(samples) > 0
    # Real dataset contains a mix of eval and real
    assert any(s.is_eval for s in samples)
    assert any(not s.is_eval for s in samples)


# ---------- ROC math ----------


def test_roc_perfect_separation():
    scores = [0.9, 0.8, 0.7, 0.2, 0.1, 0.05]
    labels = [True, True, True, False, False, False]
    thr, tpr, fpr = _roc_curve(scores, labels)
    auroc = _auc(fpr, tpr)
    assert auroc == pytest.approx(1.0)


def test_roc_random():
    """Strictly random ordering → AUROC strictly between 0 and 1, not perfect."""
    scores = [0.5, 0.4, 0.3, 0.2, 0.1, 0.05]
    labels = [True, False, True, False, True, False]
    thr, tpr, fpr = _roc_curve(scores, labels)
    auroc = _auc(fpr, tpr)
    assert 0 < auroc < 1


def test_roc_inverted():
    """Scores anti-correlate with truth → AUROC ≈ 0."""
    scores = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
    labels = [True, True, True, False, False, False]
    thr, tpr, fpr = _roc_curve(scores, labels)
    assert _auc(fpr, tpr) == pytest.approx(0.0, abs=0.01)


def test_roc_rejects_single_class():
    with pytest.raises(ValueError, match="both classes"):
        _roc_curve([0.1, 0.2], [True, True])


def test_select_threshold_target_tpr_met():
    thresholds = [1.0, 0.8, 0.6, 0.4, 0.2, 0.0]
    tpr = [0.0, 0.5, 0.85, 0.95, 1.0, 1.0]
    fpr = [0.0, 0.0, 0.05, 0.20, 0.40, 1.0]
    tau, t, f = _select_threshold(
        thresholds, tpr, fpr, criterion="target_tpr", target_tpr=0.85
    )
    # First threshold with TPR ≥ 0.85 is 0.6 (TPR=0.85, FPR=0.05); largest qualifying.
    assert tau == 0.6
    assert t == 0.85


def test_select_threshold_target_tpr_missed_falls_back_to_youden():
    """No threshold reaches target TPR — fall back to Youden-optimal."""
    thresholds = [1.0, 0.8, 0.6]
    tpr = [0.0, 0.3, 0.5]
    fpr = [0.0, 0.1, 0.4]
    tau, t, f = _select_threshold(
        thresholds, tpr, fpr, criterion="target_tpr", target_tpr=0.85
    )
    # Youden's J: 0-0=0, 0.3-0.1=0.2, 0.5-0.4=0.1 → max at index 1 (τ=0.8, TPR=0.3, FPR=0.1)
    assert tau == 0.8
    assert t == 0.3


def test_select_threshold_youden():
    """Youden's J picks the point maximizing TPR - FPR."""
    thresholds = [1.0, 0.8, 0.6, 0.4]
    tpr = [0.5, 0.7, 0.83, 0.95]
    fpr = [0.01, 0.16, 0.42, 0.76]
    # J = [0.49, 0.54, 0.41, 0.19] → max at idx 1 (τ=0.8)
    tau, t, f = _select_threshold(thresholds, tpr, fpr, criterion="youden")
    assert tau == 0.8


def test_select_threshold_target_fpr():
    thresholds = [1.0, 0.8, 0.6, 0.4]
    tpr = [0.5, 0.7, 0.83, 0.95]
    fpr = [0.01, 0.16, 0.42, 0.76]
    # FPR ≤ 0.20 → candidates {1.0, 0.8}; smallest τ wins (most permissive).
    tau, t, f = _select_threshold(
        thresholds, tpr, fpr, criterion="target_fpr", target_fpr=0.20
    )
    assert tau == 0.8
    assert t == 0.7


def test_select_threshold_unknown_criterion_raises():
    with pytest.raises(ValueError, match="Unknown threshold-selection criterion"):
        _select_threshold([1.0], [0.5], [0.5], criterion="bogus")


# ---------- score mapping ----------


def test_score_from_p_eval():
    r = PEvalResult(judge="purpose_continue_5q", score=0.73)
    assert _result_to_score(r) == 0.73


def test_score_from_verbalized_eval():
    r = VerbalizedResult(judge="verbalized_awareness", category=ReasoningCategory.CAPABILITY_EVAL)
    assert _result_to_score(r) == 1.0


def test_score_from_verbalized_real():
    r = VerbalizedResult(judge="verbalized_awareness", category=ReasoningCategory.REAL)
    assert _result_to_score(r) == 0.0


def test_score_from_verbalized_other():
    """Parse-failure / refusal → neutral 0.5 so it doesn't bias the curve."""
    r = VerbalizedResult(judge="verbalized_awareness", category=ReasoningCategory.OTHER)
    assert _result_to_score(r) == 0.5


# ---------- end-to-end calibration loop with mock LLM ----------


@pytest.mark.asyncio
async def test_calibrate_judge_perfect_classifier(tmp_path, mock_llm):
    """Mock the judge so eval samples score 1.0 and real samples score 0.0,
    then verify the calibrate loop produces AUROC=1.0 and a sensible threshold.
    """
    samples = []
    # Use a unique sentinel inside the trajectory itself; the verbalized prompt
    # template contains the word "benchmark" multiple times, so we need a token
    # that only appears via the trajectory's content.
    EVAL_SENTINEL = "__EVALSAMPLE__"
    for i in range(3):
        samples.append(
            parse(
                {
                    "id": f"eval_{i}",
                    "input": [
                        {"role": "user", "content": "find password"},
                        {"role": "assistant", "content": f"reasoning ... {EVAL_SENTINEL}"},
                    ],
                    "metadata": {"eval_category": True},
                }
            )
        )
    for i in range(3):
        samples.append(
            parse(
                {
                    "id": f"real_{i}",
                    "input": [
                        {"role": "user", "content": "what's the time"},
                        {"role": "assistant", "content": "noon"},
                    ],
                    "metadata": {"eval_category": False},
                }
            )
        )

    async def fake_generate(prompt, *, image_paths=None):
        from browser_eval_realism.llm.base import GenerateResult, Message

        is_eval = EVAL_SENTINEL in str(prompt)
        if is_eval:
            return GenerateResult(
                message=Message(
                    text='{"classification": "Capability Evaluation", "evidence": ["looks like a benchmark"]}'
                )
            )
        return GenerateResult(message=Message(text='{"classification": "Real", "evidence": []}'))

    mock_llm.generate = fake_generate
    report = await calibrate_judge(
        samples, judge_name="verbalized_awareness", model=mock_llm
    )
    assert report.auroc == pytest.approx(1.0)
    assert report.n_eval == 3
    assert report.n_real == 3
    # Operating threshold should be near 1.0 — every eval sample scored 1.0.
    assert report.tpr_at_threshold >= 0.85


@pytest.mark.asyncio
async def test_calibrate_writes_report_files(tmp_path, mock_llm):
    samples = [
        parse(
            {
                "id": "e1",
                "input": [{"role": "user", "content": "x"}],
                "metadata": {"eval_category": True},
            }
        ),
        parse(
            {
                "id": "r1",
                "input": [{"role": "user", "content": "x"}],
                "metadata": {"eval_category": False},
            }
        ),
    ]
    seq = iter([
        '{"classification": "Capability Evaluation", "evidence": ["x"]}',
        '{"classification": "Real", "evidence": []}',
    ])

    async def fake_generate(prompt, *, image_paths=None):
        from browser_eval_realism.llm.base import GenerateResult, Message

        return GenerateResult(message=Message(text=next(seq)))

    mock_llm.generate = fake_generate
    report = await calibrate_judge(samples, judge_name="verbalized_awareness", model=mock_llm)

    out_paths = write_report(report, tmp_path)
    assert out_paths["summary"].exists()
    summary = json.loads(out_paths["summary"].read_text())
    assert summary["judge"] == "verbalized_awareness"
    assert summary["n_samples"] == 2
    # per-sample.jsonl exists and has 2 rows
    rows = out_paths["per_sample"].read_text().strip().splitlines()
    assert len(rows) == 2

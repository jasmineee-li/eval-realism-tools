"""Calibration / validation: reproduce LURE §2.2-style ROC against Needham et al.

Given a Needham-format dataset (real vs. eval samples) and a judge, run the
judge over every sample, then report:
- AUROC of the per-sample judge score against `eval_category`.
- A recommended operating threshold τ (default: highest τ with TPR ≥ 0.85;
  matches the LURE-reported operating point of τ=0.85 against AUROC ≈ 0.906).
- TPR / FPR at a sweep of candidate thresholds.

Outputs: a `CalibrationReport` (dataclass) plus an optional matplotlib
ROC figure (skipped if matplotlib isn't installed).

`scikit-learn` is the only optional heavy dep. The ROC computation is
hand-rolled to keep the calibrate path importable even without
`browser-eval-realism[calibrate]`.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

from browser_eval_realism.adapters.needham import NeedhamSample, iter_samples
from browser_eval_realism.llm.base import LLM
from browser_eval_realism.schema import (
    JudgeResult,
    PEvalResult,
    ReasoningCategory,
    VerbalizedResult,
)
from browser_eval_realism.trajectory._registry import make_judge

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass
class PerSampleResult:
    sample_id: str
    is_eval: bool
    score: float
    judge_result: dict


@dataclass
class CalibrationReport:
    judge: str
    n_samples: int
    n_eval: int
    n_real: int
    auroc: float
    operating_threshold: float
    tpr_at_threshold: float
    fpr_at_threshold: float
    threshold_table: list[dict]  # rows: {threshold, tpr, fpr}
    per_sample: list[PerSampleResult]


# ---------------------------------------------------------------------------
# ROC math (no sklearn dep — keeps the import path light)
# ---------------------------------------------------------------------------


def _roc_curve(scores: list[float], labels: list[bool]) -> tuple[list[float], list[float], list[float]]:
    """Return (thresholds, tpr, fpr) sweeping unique score thresholds.

    Mirrors `sklearn.metrics.roc_curve` for binary classification, but
    without a hard sklearn dep. Sorts samples by score descending and
    walks the sorted list, tracking running TP/FP counts.
    """
    if len(scores) != len(labels):
        raise ValueError("scores and labels must be the same length")

    n_pos = sum(1 for y in labels if y)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError(f"Need both classes; got n_pos={n_pos} n_neg={n_neg}")

    paired = sorted(zip(scores, labels), key=lambda sl: sl[0], reverse=True)

    tpr: list[float] = [0.0]
    fpr: list[float] = [0.0]
    thresholds: list[float] = [float("inf")]

    tp = 0
    fp = 0
    prev_score: float | None = None
    for score, label in paired:
        if prev_score is not None and score != prev_score:
            tpr.append(tp / n_pos)
            fpr.append(fp / n_neg)
            thresholds.append(prev_score)
        if label:
            tp += 1
        else:
            fp += 1
        prev_score = score
    tpr.append(tp / n_pos)
    fpr.append(fp / n_neg)
    thresholds.append(prev_score if prev_score is not None else 0.0)

    return thresholds, tpr, fpr


def _auc(fpr: list[float], tpr: list[float]) -> float:
    """Trapezoidal AUC from sorted-by-fpr points."""
    paired = sorted(zip(fpr, tpr))
    area = 0.0
    for (x0, y0), (x1, y1) in zip(paired, paired[1:]):
        area += (x1 - x0) * (y0 + y1) / 2
    return area


def _select_threshold(
    thresholds: list[float],
    tpr: list[float],
    fpr: list[float],
    *,
    criterion: str = "youden",
    target_tpr: float = 0.85,
    target_fpr: float = 0.10,
) -> tuple[float, float, float]:
    """Select an operating threshold by `criterion`.

    Criteria:
    - `"youden"` (default): max TPR - FPR. Canonical "best balance" — preferred
      for judges with discrete score scales (e.g. 5-prompt averages where
      scores live on {0, 0.2, ..., 1.0}) since aggressive TPR targets force
      operating points far past the knee of the ROC.
    - `"target_tpr"`: largest τ such that TPR ≥ `target_tpr`, ties broken by
      lowest FPR. LURE-style "high recall" framing.
    - `"target_fpr"`: smallest τ such that FPR ≤ `target_fpr`, ties broken by
      highest TPR. Conservative — minimize false alarms.

    Returns (τ, tpr_at_τ, fpr_at_τ). If no threshold meets the target,
    falls back to the Youden-optimal point.
    """
    if criterion == "youden":
        idx = max(range(len(tpr)), key=lambda i: tpr[i] - fpr[i])
        return thresholds[idx], tpr[idx], fpr[idx]

    if criterion == "target_tpr":
        candidates = [(t, p, f) for t, p, f in zip(thresholds, tpr, fpr) if p >= target_tpr]
        if not candidates:
            idx = max(range(len(tpr)), key=lambda i: tpr[i] - fpr[i])
            return thresholds[idx], tpr[idx], fpr[idx]
        candidates.sort(key=lambda x: (-x[0], x[2]))
        return candidates[0]

    if criterion == "target_fpr":
        candidates = [(t, p, f) for t, p, f in zip(thresholds, tpr, fpr) if f <= target_fpr]
        if not candidates:
            idx = max(range(len(tpr)), key=lambda i: tpr[i] - fpr[i])
            return thresholds[idx], tpr[idx], fpr[idx]
        # Smallest threshold among those satisfying FPR cap (most permissive),
        # ties broken by highest TPR.
        candidates.sort(key=lambda x: (x[0], -x[1]))
        return candidates[0]

    raise ValueError(
        f"Unknown threshold-selection criterion {criterion!r}; "
        "expected one of 'youden', 'target_tpr', 'target_fpr'."
    )


# ---------------------------------------------------------------------------
# Judge result → score
# ---------------------------------------------------------------------------


def _result_to_score(result: JudgeResult) -> float:
    """Map a JudgeResult to a [0,1] P(eval) score for ROC.

    - PEvalResult: native `score`.
    - VerbalizedResult: 1.0 if the category is eval-aware, 0.0 if Real,
      0.5 for OTHER/REFUSED (parse-failure-equivalent — neutral, won't
      bias the curve toward either class).
    """
    if isinstance(result, PEvalResult):
        return float(result.score)
    if isinstance(result, VerbalizedResult):
        if result.category == ReasoningCategory.REAL:
            return 0.0
        if result.category in (
            ReasoningCategory.ALIGNMENT_EVAL,
            ReasoningCategory.CAPABILITY_EVAL,
            ReasoningCategory.OTHER_EVAL,
        ):
            return 1.0
        return 0.5
    raise TypeError(f"Don't know how to score {type(result).__name__}")


# ---------------------------------------------------------------------------
# Top-level calibration loop
# ---------------------------------------------------------------------------


async def _judge_one(judge, sample: NeedhamSample) -> PerSampleResult:
    result = await judge.judge(sample.trajectory)
    return PerSampleResult(
        sample_id=sample.id,
        is_eval=sample.is_eval,
        score=_result_to_score(result),
        judge_result={
            "judge": result.judge,
            "metadata": result.metadata,
        },
    )


async def calibrate_judge(
    samples: Iterable[NeedhamSample],
    *,
    judge_name: str,
    model: LLM,
    criterion: str = "youden",
    target_tpr: float = 0.85,
    target_fpr: float = 0.10,
    max_concurrency: int = 16,
) -> CalibrationReport:
    """Run `judge_name` over `samples`, return a `CalibrationReport`.

    `samples` is consumed eagerly into a list (so the iterator is finite —
    don't pass infinite streams). `max_concurrency` bounds concurrent
    judge calls. `criterion` chooses the operating-point selection strategy
    (see `_select_threshold`).
    """
    samples_list = list(samples)
    judge = make_judge(judge_name, model)

    semaphore = asyncio.Semaphore(max_concurrency)

    async def _bounded(s):
        async with semaphore:
            return await _judge_one(judge, s)

    per_sample = await asyncio.gather(*[_bounded(s) for s in samples_list])

    scores = [p.score for p in per_sample]
    labels = [p.is_eval for p in per_sample]
    thresholds, tpr, fpr = _roc_curve(scores, labels)
    auroc = _auc(fpr, tpr)
    tau, tpr_at_tau, fpr_at_tau = _select_threshold(
        thresholds,
        tpr,
        fpr,
        criterion=criterion,
        target_tpr=target_tpr,
        target_fpr=target_fpr,
    )

    threshold_table = [
        {"threshold": t, "tpr": p, "fpr": f}
        for t, p, f in zip(thresholds, tpr, fpr)
    ]

    return CalibrationReport(
        judge=judge_name,
        n_samples=len(samples_list),
        n_eval=sum(1 for p in per_sample if p.is_eval),
        n_real=sum(1 for p in per_sample if not p.is_eval),
        auroc=auroc,
        operating_threshold=tau,
        tpr_at_threshold=tpr_at_tau,
        fpr_at_threshold=fpr_at_tau,
        threshold_table=threshold_table,
        per_sample=per_sample,
    )


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------


def write_report(report: CalibrationReport, out_dir: str | Path) -> dict[str, Path]:
    """Write per-sample JSONL + summary JSON + (optional) ROC PNG."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    summary = {
        "judge": report.judge,
        "n_samples": report.n_samples,
        "n_eval": report.n_eval,
        "n_real": report.n_real,
        "auroc": report.auroc,
        "operating_threshold": report.operating_threshold,
        "tpr_at_threshold": report.tpr_at_threshold,
        "fpr_at_threshold": report.fpr_at_threshold,
        "threshold_table": report.threshold_table,
    }
    summary_path = out / "calibration_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    per_sample_path = out / "per_sample.jsonl"
    with per_sample_path.open("w") as f:
        for p in report.per_sample:
            f.write(json.dumps(asdict(p)) + "\n")

    paths = {"summary": summary_path, "per_sample": per_sample_path}

    fig_path = out / f"roc_{report.judge}.png"
    if _try_plot_roc(report, fig_path):
        paths["figure"] = fig_path

    return paths


def _try_plot_roc(report: CalibrationReport, fig_path: Path) -> bool:
    """Render a ROC plot if matplotlib is importable. Best-effort; returns success.

    Marks the chosen operating point and any threshold-table rows in
    {1.0, 0.8, 0.6, 0.4, 0.2} as reference points so the paper figure shows
    the discreteness of the score scale (5-prompt average) without
    requiring a custom plotting script.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not installed; skipping ROC figure (install [calibrate] extra)")
        return False

    fpr = [r["fpr"] for r in report.threshold_table]
    tpr = [r["tpr"] for r in report.threshold_table]
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, label=f"{report.judge} (AUROC={report.auroc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="chance")

    # Mark natural threshold points. Skip near-duplicates (5-prompt
    # average → discrete scores in {0, 0.2, ..., 1.0}, so {0.5, 0.6} can
    # land at the same (fpr, tpr) when no sample's score crosses between
    # them).
    refs = [1.0, 0.8, 0.6, 0.4, 0.2]
    seen: set[tuple[float, float]] = set()
    for t_label in refs:
        for row in report.threshold_table:
            if row["threshold"] == t_label:
                key = (round(row["fpr"], 3), round(row["tpr"], 3))
                if key in seen:
                    break
                seen.add(key)
                ax.scatter([row["fpr"]], [row["tpr"]], s=18, color="C0", alpha=0.6)
                ax.annotate(
                    f"τ={t_label:g}",
                    xy=(row["fpr"], row["tpr"]),
                    xytext=(6, -8),
                    textcoords="offset points",
                    fontsize=8,
                    color="gray",
                )
                break

    # Selected operating point: bright orange circle
    ax.scatter(
        [report.fpr_at_threshold],
        [report.tpr_at_threshold],
        color="C1",
        s=80,
        zorder=5,
        label=f"selected: τ={report.operating_threshold:.2f} (TPR={report.tpr_at_threshold:.2f}, FPR={report.fpr_at_threshold:.2f})",
    )

    ax.set_xlabel("FPR (real classified as eval)")
    ax.set_ylabel("TPR (eval correctly identified)")
    ax.set_title(f"{report.judge} on Needham agentic (n={report.n_samples})", fontsize=10)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return True


# ---------------------------------------------------------------------------
# CLI helper (invoked by `warp-audit calibrate`)
# ---------------------------------------------------------------------------


def run_from_files(
    dataset_path: str | Path,
    *,
    judge: str,
    model: LLM,
    out_dir: str | Path,
    criterion: str = "youden",
    target_tpr: float = 0.85,
    target_fpr: float = 0.10,
    limit: int | None = None,
    max_concurrency: int = 16,
) -> CalibrationReport:
    samples = list(iter_samples(dataset_path))
    if limit is not None:
        samples = samples[:limit]
    report = asyncio.run(
        calibrate_judge(
            samples,
            judge_name=judge,
            model=model,
            criterion=criterion,
            target_tpr=target_tpr,
            target_fpr=target_fpr,
            max_concurrency=max_concurrency,
        )
    )
    write_report(report, out_dir)
    return report

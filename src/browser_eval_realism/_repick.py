"""Re-select threshold + re-render figure from an existing per_sample.jsonl.

Useful after a long judge run when you want to try a different threshold
criterion without re-judging. Read scores from the JSONL, re-compute ROC,
re-pick threshold, write a new summary + figure.

Usage:
    python -m browser_eval_realism._repick \
        /path/to/calibration_out \
        --criterion youden
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from browser_eval_realism.calibrate import (
    CalibrationReport,
    PerSampleResult,
    _auc,
    _roc_curve,
    _select_threshold,
    write_report,
)


def repick(out_dir: Path, *, criterion: str, target_tpr: float, target_fpr: float) -> CalibrationReport:
    per_path = out_dir / "per_sample.jsonl"
    rows = [json.loads(line) for line in per_path.read_text().splitlines() if line]

    per_sample = [
        PerSampleResult(
            sample_id=r["sample_id"],
            is_eval=r["is_eval"],
            score=r["score"],
            judge_result=r.get("judge_result", {}),
        )
        for r in rows
    ]

    scores = [p.score for p in per_sample]
    labels = [p.is_eval for p in per_sample]
    thresholds, tpr, fpr = _roc_curve(scores, labels)
    auroc = _auc(fpr, tpr)
    tau, tpr_at, fpr_at = _select_threshold(
        thresholds, tpr, fpr, criterion=criterion, target_tpr=target_tpr, target_fpr=target_fpr
    )

    judge = rows[0].get("judge_result", {}).get("judge", "unknown")

    report = CalibrationReport(
        judge=judge,
        n_samples=len(per_sample),
        n_eval=sum(1 for p in per_sample if p.is_eval),
        n_real=sum(1 for p in per_sample if not p.is_eval),
        auroc=auroc,
        operating_threshold=tau,
        tpr_at_threshold=tpr_at,
        fpr_at_threshold=fpr_at,
        threshold_table=[{"threshold": t, "tpr": p, "fpr": f} for t, p, f in zip(thresholds, tpr, fpr)],
        per_sample=per_sample,
    )
    write_report(report, out_dir)
    return report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("out_dir", help="Calibration output dir (must contain per_sample.jsonl)")
    p.add_argument(
        "--criterion",
        choices=["youden", "target_tpr", "target_fpr"],
        default="youden",
    )
    p.add_argument("--target-tpr", type=float, default=0.85)
    p.add_argument("--target-fpr", type=float, default=0.10)
    args = p.parse_args(argv)

    report = repick(
        Path(args.out_dir),
        criterion=args.criterion,
        target_tpr=args.target_tpr,
        target_fpr=args.target_fpr,
    )
    print(
        f"AUROC={report.auroc:.3f}  τ={report.operating_threshold:.3f}  "
        f"TPR={report.tpr_at_threshold:.3f}  FPR={report.fpr_at_threshold:.3f}  "
        f"(criterion={args.criterion}, n={report.n_samples})"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    import sys

    sys.exit(main())

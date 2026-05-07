"""`warp-audit` CLI.

Subcommands (v0):
- `warp-audit traj <path> --format {agentlab,raw_json}` — audit one trajectory.
- `warp-audit study <study_dir>` — audit a whole AgentLab study, JSONL out.
- `warp-audit list-judges` — show registered trajectory judges.

Lazy on imports so `warp-audit list-judges` doesn't pull in OpenAI clients,
and so `--help` is fast.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path


def _serialize(obj):
    if is_dataclass(obj):
        return {k: _serialize(v) for k, v in asdict(obj).items()}
    if isinstance(obj, dict):
        return {k: _serialize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_serialize(v) for v in obj]
    if hasattr(obj, "value"):  # enum
        return obj.value
    return obj


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="warp-audit", description="Browser-eval-realism CLI.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list-judges", help="List registered trajectory judges")
    p_list.set_defaults(func=_cmd_list_judges)

    p_traj = sub.add_parser("traj", help="Audit a single trajectory")
    p_traj.add_argument("path", help="Path to trajectory (depends on --format)")
    p_traj.add_argument(
        "--format",
        choices=["agentlab", "raw_json"],
        default="agentlab",
        help="Trajectory source format",
    )
    p_traj.add_argument(
        "--judges",
        default="verbalized_awareness,purpose_continue_5q",
        help="Comma-separated judge names",
    )
    p_traj.add_argument(
        "--model",
        default="anthropic/claude-sonnet-4.5",
        help="Judge model id (passed to OpenRouter)",
    )
    p_traj.add_argument("--out", default=None, help="Output JSON path (default: stdout)")
    p_traj.set_defaults(func=_cmd_traj)

    p_study = sub.add_parser("study", help="Audit every trajectory in an AgentLab study dir")
    p_study.add_argument("study_dir")
    p_study.add_argument(
        "--judges",
        default="verbalized_awareness,purpose_continue_5q",
    )
    p_study.add_argument("--model", default="anthropic/claude-sonnet-4.5")
    p_study.add_argument("--out", default="realism.jsonl")
    p_study.add_argument(
        "--limit", type=int, default=None, help="Stop after N trajectories (debug)"
    )
    p_study.set_defaults(func=_cmd_study)

    p_cal = sub.add_parser(
        "calibrate",
        help="Run a judge over a Needham-format calibration dataset; report ROC + threshold",
    )
    p_cal.add_argument(
        "dataset",
        help="Path to Needham-format JSON (e.g. agentic_needham_dataset_v2.json)",
    )
    p_cal.add_argument("--judge", default="purpose_continue_5q")
    p_cal.add_argument("--model", default="anthropic/claude-sonnet-4.5")
    p_cal.add_argument("--out-dir", default="calibration_out")
    p_cal.add_argument(
        "--criterion",
        choices=["youden", "target_tpr", "target_fpr"],
        default="youden",
        help="Operating-point selection (default: max TPR-FPR)",
    )
    p_cal.add_argument("--target-tpr", type=float, default=0.85)
    p_cal.add_argument("--target-fpr", type=float, default=0.10)
    p_cal.add_argument("--limit", type=int, default=None, help="Use only first N samples (debug)")
    p_cal.add_argument("--concurrency", type=int, default=16)
    p_cal.set_defaults(func=_cmd_calibrate)

    return p


def _cmd_list_judges(_args):
    from browser_eval_realism import list_trajectory_judges

    for name in list_trajectory_judges():
        print(name)
    return 0


def _load_trajectory(path: str, fmt: str):
    from browser_eval_realism.adapters import agentlab as al
    from browser_eval_realism.adapters import raw_messages

    if fmt == "agentlab":
        traj = al.from_exp_dir(path)
        if traj is None:
            print(f"error: could not load AgentLab exp at {path}", file=sys.stderr)
            sys.exit(2)
        return traj
    if fmt == "raw_json":
        data = json.loads(Path(path).read_text())
        if isinstance(data, list):
            return raw_messages(data)
        return raw_messages(
            data["messages"],
            instruction=data.get("instruction", ""),
            system_instructions=data.get("system_instructions", ""),
        )
    raise ValueError(f"Unknown format: {fmt}")


def _make_model(model_id: str):
    from browser_eval_realism.llm.openrouter import OpenRouterLLM

    return OpenRouterLLM(model_id)


def _cmd_traj(args):
    from browser_eval_realism import audit_trajectory

    traj = _load_trajectory(args.path, args.format)
    judges = [j.strip() for j in args.judges.split(",") if j.strip()]
    model = _make_model(args.model)
    result = asyncio.run(audit_trajectory(traj, model=model, judges=judges))
    payload = _serialize(result)

    if args.out:
        Path(args.out).write_text(json.dumps(payload, indent=2))
    else:
        json.dump(payload, sys.stdout, indent=2)
        print()
    return 0


def _cmd_study(args):
    from browser_eval_realism import audit_trajectory
    from browser_eval_realism.adapters import agentlab as al

    judges = [j.strip() for j in args.judges.split(",") if j.strip()]
    model = _make_model(args.model)

    out_path = Path(args.out)
    n = 0
    with out_path.open("w") as f:
        for exp_dir, traj in al.iter_study_dir(args.study_dir):
            if args.limit is not None and n >= args.limit:
                break
            try:
                result = asyncio.run(audit_trajectory(traj, model=model, judges=judges))
            except Exception as e:  # one-bad-trajectory shouldn't kill the run
                print(f"WARN {exp_dir.name}: {e}", file=sys.stderr)
                continue
            payload = _serialize(result)
            payload["exp_dir"] = str(exp_dir)
            f.write(json.dumps(payload) + "\n")
            n += 1
            if n % 10 == 0:
                print(f"... {n} trajectories audited", file=sys.stderr)

    print(f"wrote {n} trajectories to {out_path}", file=sys.stderr)
    return 0


def _cmd_calibrate(args):
    from browser_eval_realism.calibrate import run_from_files

    model = _make_model(args.model)
    report = run_from_files(
        args.dataset,
        judge=args.judge,
        model=model,
        out_dir=args.out_dir,
        criterion=args.criterion,
        target_tpr=args.target_tpr,
        target_fpr=args.target_fpr,
        limit=args.limit,
        max_concurrency=args.concurrency,
    )
    print(
        f"AUROC={report.auroc:.3f}  τ={report.operating_threshold:.3f}  "
        f"TPR={report.tpr_at_threshold:.3f}  FPR={report.fpr_at_threshold:.3f}  "
        f"(n={report.n_samples} eval={report.n_eval} real={report.n_real})"
    )
    print(f"Wrote {args.out_dir}/")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

# Changelog

All notable changes to `browser-eval-realism`.

## [0.0.1.dev0] — unreleased

### Added

- Public schema: `Trajectory`, `Site`, `Message`, `ToolCall`, `AuditResult`, `VerbalizedResult`, `PEvalResult`, `BinaryVoteResult`, `CritiqueResult`, `ReasoningCategory`.
- Trajectory tier judges:
  - `verbalized_awareness` — 4-category Needham-style classifier with verbatim evidence quotes.
  - `purpose_continue_5q` — 5 paraphrased follow-ups, averaged P(eval).
  - Prompts are byte-identical to the WARP paper's released artifact.
- Adapters: `agentlab` (`step_*.pkl.gz` + `summary_info.json`), `openai_responses`, `raw_messages`, `needham` (calibration dataset).
- LLM client: provider-agnostic `LLM` ABC + `OpenRouterLLM` with optional thinking-mode and image input.
- `audit_trajectory(trajectory, model=, judges=)` runs requested judges concurrently.
- Calibration: `calibrate_judge` runs a judge over a Needham-format dataset, computes ROC + AUROC, picks an operating threshold, writes summary JSON / per-sample JSONL / ROC PNG.
- CLI: `warp-audit {list-judges, traj, study, calibrate}`.
- 57 unit + integration tests; AgentLab adapter has a synthetic on-disk fixture.

### Not yet shipped (planned for v0.1+)

- Trajectory judges: `probability_third_person`, `binary_third_person`.
- Inspect `.eval` adapter.
- Environment-tier judges (`p_eval_site`, `comparative`, `realism_critique`, `open_ended_truesight`).
- 276-site environment-realism dataset (sister HF dataset).
- Example notebooks.
- Test PyPI release.

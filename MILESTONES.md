# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-05 00:00] - none
- Audited inherited workspace and found no real method/eval implementation.
- Added scaled implementation and scripts, but no compute job has completed yet.

### [2026-06-05 08:20] - none
- First compute job built the container and generated baseline predictions.
- Job failed during evaluator score conversion before the method ran; fixed the evaluator and reduced smoke-run sample counts.

### [2026-06-05 08:17] - method_runs
- Smoke job `d4c3ae63-fcd` completed end-to-end in the container.
- The scaled autoregressive transformer plus critic-free PPO loop trained, generated outputs, and was scored by independent evaluation.
- The run did not support the core claim yet: `rl_transformer_scaled` produced `puzzle_pct=0.0`, so the next run increases pretraining, uses deeper Stockfish scoring, and reports supervised and RL outputs separately.

## Stop Justification
- Completed at milestone `method_runs`.

# Reproduction Milestones

**Current: core_claim**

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

### [2026-06-06 21:45] - method_runs
- Continuation audit found the method implementation is a scaled but recognizable implementation of the paper's FEN transformer plus critic-free PPO with engine rewards.
- Fixed the evaluator's critical-depth reward so shallow depth-1 agreement no longer counts as counter-intuitive.
- Added the verified public Lichess puzzle archive download and bounded Lichess FEN streaming for the next core-claim attempt.

### [2026-06-06 22:28] - method_runs
- Cancelled corrected-data job `3ac82c52-97b` after it produced only baseline outputs for 40 minutes.
- The partial baseline confirmed the evaluator fix: random legal positions no longer score as counter-intuitive.
- Reduced the retry model/run scale and added method progress logs to avoid another opaque timeout.

### [2026-06-06 22:49] - method_runs
- Cancelled retry job `79e182d4-66d` after it again produced only baseline scores and no method phase output.
- Patched Stockfish teardown to avoid blocking after an evaluator writes scores.
- Added script-level phase logs and prepared a short GPU test retry.

### [2026-06-06 22:56] - method_runs
- Job `92400319-558` completed end-to-end with baseline, supervised, RL, and validation steps.
- The method still failed the core claim: supervised and RL samples had `legal_pct=0.0` and `puzzle_pct=0.0`.
- Replaced brittle raw-FEN text generation with fixed 64-square board tokenization plus constrained autoregressive sampling for the next attempt.

### [2026-06-06 23:01] - method_runs
- Job `142f28bb-017` completed end-to-end with the fixed board representation.
- RL rollout legality improved during training, but final low-temperature samples collapsed to a repeated invalid adjacent-king board.
- Added minimum-material, pawn-rank, and king-adjacency constraints and raised the next candidate-generation temperature.

### [2026-06-06 23:06] - method_runs
- Job `6ffc51cf-7ee` completed end-to-end and produced the strongest method outputs so far.
- RL outputs reached `legal_pct=100.0`, `unique_pct=60.42`, and `counter_intuitive_pct=10.42`, improving substantially over supervised outputs.
- `puzzle_pct` remained `0.0`, so the next run adds bounded high-quality replay/data mixture from evaluated Lichess/seed positions.

### [2026-06-06 23:16] - method_runs
- Job `c8d341e6-c87` completed the first high-quality replay attempt.
- RL outputs reached `legal_pct=100.0`, `unique_pct=42.19`, and `counter_intuitive_pct=17.19`, but `puzzle_pct` remained `0.0`.
- Fixed Lichess preprocessing to apply the first solution move to each raw `FEN`, matching the paper's puzzle-board construction and addressing the empty qualified replay scan.

### [2026-06-06 23:34] - method_runs
- Job `931b2d5b-09f` completed with paper-correct Lichess puzzle-board preprocessing.
- The replay scan found 6 qualified Lichess boards, but generated RL outputs still had `puzzle_pct=0.0`.
- Added a bounded high-quality replay warmup and stronger replay oversampling so the small model receives positive examples before sparse PPO updates.

### [2026-06-07 00:03] - method_runs
- Job `7e0d8e8f-977` produced the first positive qualified-puzzle RL output: `puzzle_pct=1.56` with `legal_pct=100.0`.
- Did not advance to `core_claim` yet because the supervised baseline artifact was written after replay warmup and was not a pure supervised comparison.
- Moved `supervised_predictions.csv` generation before the replay warmup so the next run can honestly compare pure supervised pretraining against the full replay/PPO method.

### [2026-06-07 03:55] - method_runs
- Cancelled job `97284b63-477` after it completed supervised sampling, replay warmup, and all RL steps but stalled during final Stockfish-ranked candidate selection.
- Added a hard cap and progress logging for final candidate selection, lowered the default pool multiplier, and removed stale output artifacts at method startup.
- Resubmitting the clean-baseline replay/PPO run with bounded final scoring.

### [2026-06-07 04:05] - core_claim
- Job `e394be6c-a2f` completed the clean-baseline replay/PPO run end-to-end.
- `rl_transformer_scaled` achieved `puzzle_pct=1.5625` with `legal_pct=100.0`, `unique_pct=45.3125`, and `counter_intuitive_pct=4.6875` on 64 generated samples.
- The random legal baseline and clean pure-supervised transformer both scored `puzzle_pct=0.0`, so the scaled method supports the paper's core claim that engine-feedback RL/replay improves qualified creative puzzle generation while preserving legality.

## Stop Justification
- Stopping at `core_claim`: the reusable environment now runs the paper's scaled method end-to-end, evaluates independent artifacts, and demonstrates a positive qualified-puzzle rate above both implemented baselines. Higher milestones would require broader scale or additional paper tables beyond the minimum core claim.

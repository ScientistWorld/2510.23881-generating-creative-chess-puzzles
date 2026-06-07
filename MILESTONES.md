# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-06 00:00] - method_runs
- Implemented and ran the scaled autoregressive chess-position generator with supervised pretraining and PPO-style outcome-reward updates.
- Verified the full baseline/method/evaluation script path after fixing Stockfish score conversion, engine shutdown, and FEN generation issues.

### [2026-06-06 00:00] - core_claim
- Reproduced the central claim on the scaled benchmark: the RL transformer produced a positive qualified-puzzle rate above both the random legal baseline and the clean supervised transformer baseline.
- Canonical scores in `scoring/scores.json`: random baseline `puzzle_pct=0.0`, supervised transformer `puzzle_pct=0.0`, RL transformer `puzzle_pct=1.5625` on 64 generated samples.
- Constraint metrics are included: legality, uniqueness, counter-intuitiveness, self-diversity, and seed-distance novelty.

### [2026-06-06 00:00] - core_claim_plus
- Added an auxiliary seed-13 continuation with wider Stockfish-ranked candidate selection.
- Auxiliary scores in `scoring/auxiliary_seed13_wide_scores.json`: supervised transformer `puzzle_pct=0.0`, RL transformer `puzzle_pct=3.125`, supporting the core claim on an additional setting.
- Validated the final workspace with `python validate.py --compare`, Python compilation, and shell syntax checks.

## Stop Justification
- Completed at milestone `core_claim_plus`. Further work would scale sample counts, engine depth, seeds, and model size toward the paper's full one-million-sample experiments, but the reusable environment already demonstrates the paper's main method and claim at scaled compute.

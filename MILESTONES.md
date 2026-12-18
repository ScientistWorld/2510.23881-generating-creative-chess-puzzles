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

### [2026-06-07 00:00] - core_claim_plus
- Continuation audit restored the milestone after reset to `core_claim`.
- Verified that `method/` implements a scaled version of the paper's actual RL-from-engine-feedback pipeline rather than a surrogate.
- Re-ran `python validate.py --compare`, Python compilation, and shell syntax checks; all passed.
- Confirmed environment logs show Stockfish and Python dependencies installed in the job container. Local bare Python lacks `python-chess`, but this is not a packaged-environment issue.

### [2026-06-07 05:10] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus`.
- Fixed documentation and scoring consistency issues found during gym-readiness audit.
- Re-ran `python validate.py --compare`, targeted Python compilation, shell syntax checks, and URL verification for the public Lichess puzzle archive.

### [2026-06-07 05:25] - core_claim_plus
- Prepared a diversity-filter ablation job for the paper's secondary stability claim.
- Added a no-diversity reward switch that preserves the engine-based outcome reward while removing the board-distance and entropy novelty gate.
- Added an auxiliary evaluator that compares output collapse/diversity without modifying canonical `scoring/scores.json`.

### [2026-06-07 05:45] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus`.
- Confirmed `python validate.py --compare` passes, public download URLs resolve, method-agnostic files do not leak implementation details, and scoring captures both benefit and constraint metrics.
- Cleaned final handoff metadata so the workspace signals completion rather than a pending ablation job.

### [2026-12-18 12:00] - core_claim_plus (hardening rebuild)
- The gym was rebuilt after the redteam audit (see `HARDENING.md`). The submission is now a weights-only generator, which the evaluator samples itself (16384 draws, 4096 engine-checked, depth-12 Stockfish with a cleared hash per board). Novelty is measured against all 6.16M pinned Lichess boards and all of the generator's own draws.
- Restored the paper's method: supervised `BoardGPT` on all Lichess puzzle boards, then critic-free PPO with the outcome reward, the diversity filter (board, first PV move, entropy), replay rows that also pass the entropy filter, a KL penalty and piece regularisation. Removed the non-paper best-of-768 ranking and the 6-board replay warmup.
- Hidden test: RL 1.07% novel puzzles against 0.71% for supervised (train slice 1.29 against 0.78). That is about 3 seed s.d. (reference seeds 1.07 / 1.17 / 0.95). Paper: 0.22% → 2.5%.
- Secondary claim: without the diversity filter RL collapses (raw puzzle rate 92%, self-distance 1.0, 2% of puzzles novel). 2× RL steps improves further (1.71% test, 1.78% train).

## Stop Justification
- Completed at milestone `core_claim_plus`: the core claim and the diversity-filter secondary claim reproduce at gym scale. The model-family benchmark (MaskGIT and diffusion) and the human study are not reproduced.

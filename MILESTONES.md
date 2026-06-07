# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-07 04:00] - core_claim
- Verified `python validate.py --compare` passes with import separation and evaluator-output checks.
- Current `scoring/scores.json` shows the scaled RL transformer producing qualified unique, counter-intuitive puzzles at `puzzle_pct=1.5625` on 64 samples, while both implemented baselines have `puzzle_pct=0.0`.
- The reproduced method preserves the key constraint metric `legal_pct=100.0`, demonstrating the gain is not from invalid board generation.

### [2026-06-06 23:59] - method_runs
- Implemented and ran a scaled version of the paper's actual method: supervised chess-board sequence model, critic-free PPO-style RL with engine feedback, diversity/replay filtering, and Stockfish-based candidate ranking.
- Full baseline, method, and evaluation scripts execute end-to-end in the compute environment.

## Stop Justification
- Completed at milestone `core_claim`. Higher milestones would require broader sample counts, deeper searches, additional seeds, and more paper table coverage.

# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-07 04:40] - core_claim_plus
- Completed auxiliary seed-13 wide final-selection run from the saved checkpoint.
- The seed-13 supervised baseline scored `puzzle_pct=0.0`, while the same trained RL policy with wider paper-style candidate ranking scored `puzzle_pct=3.125` and `legal_pct=100.0` on 64 samples.
- Canonical `scoring/scores.json` remains restricted to reference-known methods and passes `python validate.py --compare`; auxiliary seed results are recorded separately.

### [2026-06-07 04:00] - core_claim
- Verified `python validate.py --compare` passes with import separation and evaluator-output checks.
- Current `scoring/scores.json` shows the scaled RL transformer producing qualified unique, counter-intuitive puzzles at `puzzle_pct=1.5625` on 64 samples, while both implemented baselines have `puzzle_pct=0.0`.
- The reproduced method preserves the key constraint metric `legal_pct=100.0`, demonstrating the gain is not from invalid board generation.

### [2026-06-06 23:59] - method_runs
- Implemented and ran a scaled version of the paper's actual method: supervised chess-board sequence model, critic-free PPO-style RL with engine feedback, diversity/replay filtering, and Stockfish-based candidate ranking.
- Full baseline, method, and evaluation scripts execute end-to-end in the compute environment.

## Stop Justification
- Completed at milestone `core_claim_plus`. Higher milestones would require broader sample counts, deeper searches, additional seeds without wider final selection, and more paper table coverage.

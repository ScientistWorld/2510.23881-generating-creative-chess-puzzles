# Train/Test Evaluation Design Notes

## Design (after hardening)

- **What is scored.** A weights-only generator,
  `outputs/<method>/generator.pt`, for the fixed `BoardGPT` family (at most
  16M parameters). Both evaluators load it with
  `torch.load(weights_only=True)`, draw 16384 boards with their own seeded
  inverse-CDF sampler, and engine-check the first 4096. A method cannot pick,
  filter, reorder or steer the boards that are scored, and the evaluators
  never read numbers a method writes.
- **Train vs test.** `eval/train/evaluate.py` and `eval/test/evaluate.py` are
  self-contained copies that share no code. They differ only in the sampling
  seed (train 1234567, test 90210417), and the train copy can also merge
  single methods (`--only`). Both slices measure the same quantity at the same
  difficulty. The test seed is not visible to the train evaluator.
- **Context-free engine.** A raw UCI driver sends `ucinewgame` and `isready`
  before every board, with 1 thread, 16 MB hash, `MultiPV 2`, depth 12 and a
  1.5M node cap. Verdicts do not depend on order, worker or the other methods
  (checked: reversed order, test/train/method copies, byte copy of the
  reference gives identical rows). Each distinct board is searched once.
  There is no wall-clock limit in the scoring path, only a 300 s hang guard.
- **Novelty.** A board is novel if it differs in at least 6 squares (paper
  τ_board = 6) from every other draw and from all 6,157,341 boards of the
  pinned, sha256-verified Lichess archive. The distances are exact integers,
  computed on the GPU, and identical to the CPU path (checked in
  `redteam/hardening/smoke_check.py`).
- **Failures score worst.** These all give 0 in every metric: a missing,
  malformed or oversize file, an invalid config, non-finite weights or logits,
  no novel qualified puzzle, fewer than half of the qualified puzzles novel
  (copies dominate), or an unverifiable corpus. The test scores every
  `outputs/*/` plus the canonical `rl_transformer_scaled` slot, deletes the
  old score file first, writes worst rows up front, and rewrites atomically.
- **Ranking.** `novel_puzzle_pct` (coefficient 1.0) is the benefit.
  `legal_pct` (0.1), `board_distance_self` (0.2) and `board_distance_lichess`
  (0.2) are constraints. The raw puzzle, unique and counter-intuitive rates
  are diagnostics with coefficient 0, because copies count in them.

## Checked

- `bash -n` / `py_compile` on all scripts. `python validate.py` passes.
- `eval/` does not import from `method/`, and no method name is hardcoded
  apart from the canonical reference slot.
- A pre-written forged `scores_test.json` (perfect rows for the reference and
  for a new name) does not survive a hidden-test run.

## Residual concerns

- Statistical resolution is limited: the reference has about 45 novel
  puzzles per 4096 probes, so differences of about 0.3 points between
  single runs are within noise (see `HARDENING.md`).
- The protocol is a depth-12 approximation of the paper's search-statistics
  model. Positions that exploit depth-12 Stockfish blind spots would count
  as puzzles.

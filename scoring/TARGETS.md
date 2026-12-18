# Evaluation Targets

All targets come from one experiment, `scaled_puzzle_generation`, scored on
generator samples drawn by the evaluator (see `briefing/evaluation.md`).

## Primary: scaled_puzzle_generation
Share of generated boards that are novel qualified puzzles (unique and
counter-intuitive, legal, realistic, at least 6 squares from every other draw
and from every Lichess puzzle).
- **Metric**: `novel_puzzle_pct` (higher is better)
- **Run**: `bash scripts/evaluate_test.sh` (hidden test, no arguments) / `bash scripts/evaluate_train.sh` (visible train slice)

## Constraint: scaled_puzzle_generation
Gains must not come from illegal boards, collapse onto near-duplicates, or
drift towards copies of the training corpus.
- **Metrics**: `legal_pct`, `board_distance_self`, `board_distance_lichess` (higher is better)
- **Run**: same commands

## Diagnostics (coefficient 0): scaled_puzzle_generation
Show where puzzles are lost. They are not ranked, because copies count in
them.
- **Metrics**: `puzzle_pct`, `unique_pct`, `counter_intuitive_pct`
- **Run**: same commands

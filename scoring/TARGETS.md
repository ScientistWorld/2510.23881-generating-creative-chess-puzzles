# Evaluation Targets

## Primary: scaled_puzzle_generation
Tests whether generated chess positions satisfy the central puzzle-quality condition.
- **Metric**: `puzzle_pct` (higher is better)
- **Run**: `bash scripts/evaluate.sh <method_name> <predictions.csv>`

## Constraint: scaled_puzzle_generation
Tests whether gains are achieved while preserving legal, non-collapsed, novel outputs.
- **Metrics**: `legal_pct`, `board_distance_self`, and `board_distance_seed` (higher is better)
- **Run**: `bash scripts/evaluate.sh <method_name> <predictions.csv>`

## Supporting: scaled_puzzle_generation
Separates the two ingredients of a qualified puzzle.
- **Metrics**: `unique_pct`, `counter_intuitive_pct`, and `mean_counter_reward` (higher is better)
- **Run**: `bash scripts/evaluate.sh <method_name> <predictions.csv>`

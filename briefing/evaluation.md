# Evaluation

## Dataset

The original paper evaluates generated positions against the Lichess Puzzler dataset and Lichess game positions. This reproduction uses the public Lichess puzzle archive when `scripts/download.sh` has been run, plus a small tracked seed set of legal tactical FEN positions for a scaled benchmark. Following the paper's dataset protocol, the method applies the first UCI move from the Lichess `Moves` column to the raw `FEN` row before using it as a puzzle board. Future methods must write generated FEN strings to a CSV file with a `fen` column.

## Metrics

The evaluator computes:

- Legal percentage: generated FEN strings that parse as valid, non-terminal chess positions.
- Unique percentage: positions whose best move is sufficiently better than the second-best move under engine analysis.
- Counter-intuitive percentage: positions whose selected best move is found later by progressively deeper engine search, with the paper's critical-depth reward threshold.
- Puzzle percentage: positions satisfying both uniqueness and counter-intuitiveness.
- Board distance to seed and self: Levenshtein distance over board strings, measuring novelty and diversity.
- Mean counter-intuitiveness reward: average reward component over generated samples.

## Evaluation Protocol

Run `scripts/evaluate.sh <method_name> <predictions.csv>`. Evaluation code lives in `eval/` and does not import from `method/`, so any future method can be scored if it follows the same output format.

The scaled evaluator uses Stockfish if available, falling back to a deterministic material heuristic only for local smoke tests without Stockfish. Compute jobs install Stockfish in the container.

## Baselines

The included baseline samples legal positions from random chess games. The paper's primary baseline is a supervised chess-position generator trained on Lichess puzzles; the scaled reproduction reports the random legal baseline and the proposed RL generator through the same evaluator.

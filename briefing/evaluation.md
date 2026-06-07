# Evaluation

## Dataset

The original paper evaluates generated positions against the Lichess Puzzler dataset and Lichess game positions. This reproduction uses the public Lichess puzzle archive when `scripts/download.sh` has been run, plus a small tracked seed set of legal tactical FEN positions for a scaled benchmark. Following the paper's dataset protocol, the method applies the first UCI move from the Lichess `Moves` column to the raw `FEN` row before using it as a puzzle board. Future methods must write generated FEN strings to a CSV file with a `fen` column.

## Metrics

The evaluator computes:

- Legal percentage: generated FEN strings that parse as valid, non-terminal chess positions.
- Unique percentage: positions whose best move is sufficiently better than the second-best move under engine analysis.
- Counter-intuitive percentage: positions whose selected best move is found later by progressively deeper engine search, with a fixed critical-depth threshold.
- Puzzle percentage: positions satisfying both uniqueness and counter-intuitiveness.
- Board distance to seed and self: Levenshtein distance over board strings, measuring novelty and diversity.
- Mean counter-intuitiveness reward: average reward component over generated samples.

## Evaluation Protocol

Run `scripts/evaluate.sh <method_name> <predictions.csv>`. Evaluation code lives in `eval/` and does not import from `method/`, so any future method can be scored if it follows the same output format.

The scaled evaluator uses Stockfish if available, falling back to a deterministic material heuristic only for local smoke tests without Stockfish. Compute jobs install Stockfish in the container.

## Included Comparison Artifacts

The packaged outputs include a random legal-position generator and two learned-position generator artifacts. They are scored through the same evaluator as any future submission and are provided only as comparison points for the scaled benchmark.

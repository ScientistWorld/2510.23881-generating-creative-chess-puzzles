# Scientist Constraints

## Data

Use only the public Lichess puzzle archive fetched by `scripts/download.sh` and the tracked seed positions in `data/seed_puzzles.csv` for the scaled benchmark. Do not add other external chess puzzle corpora to improve the scaled score; doing so would turn the benchmark into a data-scaling contest.

## Output Format

Generated submissions must be CSV files with a `fen` column and must be evaluated by `scripts/evaluate.sh`. Do not modify `eval/` or `scoring/reference.json` when reporting comparable scores.

## Engine Protocol

Keep the Stockfish-based legality, uniqueness, and counter-intuitiveness evaluation protocol fixed. Do not lower thresholds or bypass engine analysis to inflate puzzle rates.

## Resource Scale

For comparable scaled results, keep generated sample counts and engine depth in the same order as the submitted run unless reporting a separately named experiment. Improvements should come from better search/training methodology, not simply evaluating millions more candidates and selecting the top few.

## Compliance Checklist

- [ ] Uses `data/seed_puzzles.csv` as the only scaled training seed data.
- [ ] Writes generated positions to a CSV with a `fen` column.
- [ ] Scores are produced by `scripts/evaluate.sh` without editing `eval/`.
- [ ] Uniqueness and counter-intuitiveness thresholds are unchanged.
- [ ] Reported comparable runs do not rely on a much larger candidate pool.

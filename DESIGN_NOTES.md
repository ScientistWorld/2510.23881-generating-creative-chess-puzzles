# Train/Test Evaluation Design Notes

## Checked

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The test script invokes `eval/test/evaluate.py` and writes `scoring/scores_test.json`; the train script invokes `eval/train/evaluate.py` and writes `scoring/scores_train.json`.
- Checked for hardcoded method defaults in the split scripts. The split evaluators discover `outputs/*/predictions.csv` artifacts or reuse the train manifest for test scoring.
- Checked for train/test cross-imports with grep. The split evaluators only import the neutral `eval/chess_metrics.py` helper, not each other.
- Checked for forbidden paper-agreement metric names. The scored metric names measure chess puzzle quality and constraints, not distance from paper-reported numbers.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Ran `bash -n` on both split shell scripts.

## Changed

- Fixed the split from two independent hash samples into a true complementary partition. Train now keeps positions with `split_value < 0.5`; test keeps positions with `split_value >= 0.5` using the same salt. This makes a method that overfits the visible hash slice visibly fail on the held-out complement instead of benefiting from overlap between two independently salted samples.
- Added `sample_volume_pct`, a capped per-slice volume metric. It reaches 100 once a slice has at least 24 generated positions, so tiny curated submissions are penalized without rewarding arbitrarily large CSV files.
- Added manifest metadata recording the exact selection rule and minimum slice sample count for both slices.
- Added required `description` fields for every metric in `scoring/reference.json`.

## Runtime Concerns For Next Iteration

- Verify that typical 64-row prediction artifacts still put enough rows in each half of the hash partition. The cap is set at 24 per slice to allow normal binomial variation, but this should be confirmed when runtime evaluation is allowed.
- Verify that `sample_volume_pct` appears in both `scores_train.json` and `scores_test.json` after split evaluation. The canonical unsplit evaluator was not edited in this design-only pass.
- Watch for metric saturation: `legal_pct` may be near 100 for constrained generators, so shortcut resistance depends mostly on `puzzle_pct`, `unique_pct`, counter-intuitiveness metrics, seed/self board distance, and the new capped volume check.

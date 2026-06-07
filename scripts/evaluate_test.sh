#!/bin/bash
# Held-out test-slice evaluator for the research gym.
#
# Usage mirrors scripts/evaluate.sh:
#   ./scripts/evaluate_test.sh <method_and_run_name>
#   ./scripts/evaluate_test.sh <method_and_run_name> <predictions.csv>
#
# With no arguments, every method present in scoring/scores_train.json is
# rescored on eval/test/ using the same prediction artifacts.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p scoring

ENGINE_DEPTH="${ENGINE_DEPTH:-3}"

echo "[evaluate_test] scoring held-out test slice at depth $ENGINE_DEPTH"
python eval/test/evaluate.py "$@" \
  --max-depth "$ENGINE_DEPTH" \
  --scores scoring/scores_test.json \
  --train-scores scoring/scores_train.json \
  --train-manifest scoring/eval_train_artifacts.json \
  --manifest scoring/eval_test_artifacts.json
echo "[evaluate_test] wrote scoring/scores_test.json"

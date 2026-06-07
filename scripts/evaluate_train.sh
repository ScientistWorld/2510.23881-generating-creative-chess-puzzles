#!/bin/bash
# Visible train-slice evaluator for the research gym.
#
# Usage mirrors scripts/evaluate.sh:
#   ./scripts/evaluate_train.sh <method_and_run_name>
#   ./scripts/evaluate_train.sh <method_and_run_name> <predictions.csv>
#
# With no arguments, all outputs/*/predictions.csv artifacts are scored.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p scoring

ENGINE_DEPTH="${ENGINE_DEPTH:-3}"

echo "[evaluate_train] scoring visible train slice at depth $ENGINE_DEPTH"
python eval/train/evaluate.py "$@" \
  --max-depth "$ENGINE_DEPTH" \
  --scores scoring/scores_train.json \
  --manifest scoring/eval_train_artifacts.json
echo "[evaluate_train] wrote scoring/scores_train.json"

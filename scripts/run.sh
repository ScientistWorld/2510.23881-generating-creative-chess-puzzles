#!/bin/bash
# Score the visible train and held-out test slices against existing outputs.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

export ENGINE_DEPTH="${ENGINE_DEPTH:-3}"

rm -f \
  scoring/scores_train.json \
  scoring/scores_test.json \
  scoring/eval_train_artifacts.json \
  scoring/eval_test_artifacts.json

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh

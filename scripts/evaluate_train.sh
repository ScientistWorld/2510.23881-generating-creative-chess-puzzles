#!/bin/bash
# Visible train-slice evaluator (same protocol as the hidden test, its own
# sampling seed).  With no arguments every outputs/<method>/generator.pt is
# scored and scoring/scores_train.json is rewritten; with method names as
# arguments only those are scored and merged into the existing file.
#   ./scripts/evaluate_train.sh
#   ./scripts/evaluate_train.sh my_method other_method
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
mkdir -p scoring
if [ "$#" -gt 0 ]; then
  python eval/train/evaluate.py --outputs-dir outputs --scores scoring/scores_train.json --details scoring/eval_train_details.json --only "$@"
else
  python eval/train/evaluate.py --outputs-dir outputs --scores scoring/scores_train.json --details scoring/eval_train_details.json
fi
echo "[evaluate_train] wrote scoring/scores_train.json"

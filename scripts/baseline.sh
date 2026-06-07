#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

NAME="${1:-random_legal_baseline}"
SAMPLES="${SAMPLES:-64}"

echo "[baseline] generating $SAMPLES samples for $NAME"
python baseline/random_legal.py --out "outputs/$NAME" --samples "$SAMPLES"
echo "[baseline] evaluating $NAME"
bash scripts/evaluate.sh "$NAME" "outputs/$NAME/predictions.csv"
echo "[baseline] done $NAME"

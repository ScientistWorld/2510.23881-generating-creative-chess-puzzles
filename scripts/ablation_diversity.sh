#!/bin/bash
# Auxiliary ablation for the paper's diversity-filtering claim.
#
# Trains the same scaled RL method with the reward novelty/entropy gate
# disabled, then compares its output diversity against the full method.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

FULL_METHOD_PREDICTIONS="${FULL_METHOD_PREDICTIONS:-outputs/method/predictions.csv}"
ABLATION_OUT="${ABLATION_OUT:-outputs/method_no_diversity}"
ENGINE_DEPTH="${ENGINE_DEPTH:-3}"

if [ ! -f "$FULL_METHOD_PREDICTIONS" ]; then
  echo "[ablation_diversity] missing full-method predictions at $FULL_METHOD_PREDICTIONS" >&2
  echo "[ablation_diversity] run scripts/reproduce.sh or scripts/method.sh first" >&2
  exit 1
fi

echo "[ablation_diversity] training no-diversity reward ablation"
SKIP_METHOD_EVAL=1 DISABLE_DIVERSITY_FILTER=1 bash scripts/method.sh "$ABLATION_OUT"

echo "[ablation_diversity] writing auxiliary diversity ablation scores"
python eval/diversity_ablation.py \
  --max-depth "$ENGINE_DEPTH" \
  --out scoring/diversity_ablation_scores.json \
  --artifact rl_transformer_scaled "$FULL_METHOD_PREDICTIONS" \
  --artifact rl_no_diversity_filter "$ABLATION_OUT/predictions.csv"

echo "[ablation_diversity] done"

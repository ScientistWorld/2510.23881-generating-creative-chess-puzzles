#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

OUT="${1:-outputs/method}"
PRETRAIN_STEPS="${PRETRAIN_STEPS:-80}"
RL_STEPS="${RL_STEPS:-16}"
SAMPLES="${SAMPLES:-64}"
ENGINE_DEPTH="${ENGINE_DEPTH:-3}"
METHOD_BATCH_SIZE="${METHOD_BATCH_SIZE:-16}"
SUPERVISED_TEMPERATURE="${SUPERVISED_TEMPERATURE:-0.2}"
FINAL_TEMPERATURE="${FINAL_TEMPERATURE:-0.1}"
LICHESS_LIMIT="${LICHESS_LIMIT:-2048}"
LICHESS_POSITION_MODE="${LICHESS_POSITION_MODE:-after_first_move}"
FINAL_POOL_MULTIPLIER="${FINAL_POOL_MULTIPLIER:-8}"
FINAL_MAX_CANDIDATES="${FINAL_MAX_CANDIDATES:-768}"
QUALITY_SCAN_LIMIT="${QUALITY_SCAN_LIMIT:-1024}"
QUALITY_REPLAY_LIMIT="${QUALITY_REPLAY_LIMIT:-64}"
QUALITY_SUPERVISED_COPIES="${QUALITY_SUPERVISED_COPIES:-8}"
QUALITY_FINETUNE_STEPS="${QUALITY_FINETUNE_STEPS:-0}"
DISABLE_DIVERSITY_FILTER="${DISABLE_DIVERSITY_FILTER:-0}"
SKIP_METHOD_EVAL="${SKIP_METHOD_EVAL:-0}"

EXTRA_ARGS=()
if [ "$DISABLE_DIVERSITY_FILTER" = "1" ]; then
  EXTRA_ARGS+=(--disable-diversity-filter)
fi

echo "[method.sh] training method into $OUT"
python -u method/train_rl.py \
  --out "$OUT" \
  --pretrain-steps "$PRETRAIN_STEPS" \
  --rl-steps "$RL_STEPS" \
  --batch-size "$METHOD_BATCH_SIZE" \
  --samples "$SAMPLES" \
  --engine-depth "$ENGINE_DEPTH" \
  --supervised-temperature "$SUPERVISED_TEMPERATURE" \
  --final-temperature "$FINAL_TEMPERATURE" \
  --lichess-limit "$LICHESS_LIMIT" \
  --lichess-position-mode "$LICHESS_POSITION_MODE" \
  --final-pool-multiplier "$FINAL_POOL_MULTIPLIER" \
  --final-max-candidates "$FINAL_MAX_CANDIDATES" \
  --quality-scan-limit "$QUALITY_SCAN_LIMIT" \
  --quality-replay-limit "$QUALITY_REPLAY_LIMIT" \
  --quality-supervised-copies "$QUALITY_SUPERVISED_COPIES" \
  --quality-finetune-steps "$QUALITY_FINETUNE_STEPS" \
  "${EXTRA_ARGS[@]}"

if [ "$SKIP_METHOD_EVAL" != "1" ]; then
  echo "[method.sh] evaluating supervised transformer"
  bash scripts/evaluate.sh supervised_transformer "$OUT/supervised_predictions.csv"
  echo "[method.sh] evaluating RL transformer"
  bash scripts/evaluate.sh rl_transformer_scaled "$OUT/predictions.csv"
fi
echo "[method.sh] done"

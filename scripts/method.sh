#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

OUT="${1:-outputs/method}"
PRETRAIN_STEPS="${PRETRAIN_STEPS:-80}"
RL_STEPS="${RL_STEPS:-16}"
SAMPLES="${SAMPLES:-64}"
ENGINE_DEPTH="${ENGINE_DEPTH:-3}"
METHOD_BATCH_SIZE="${METHOD_BATCH_SIZE:-16}"

python method/train_rl.py \
  --out "$OUT" \
  --pretrain-steps "$PRETRAIN_STEPS" \
  --rl-steps "$RL_STEPS" \
  --batch-size "$METHOD_BATCH_SIZE" \
  --samples "$SAMPLES" \
  --engine-depth "$ENGINE_DEPTH"

bash scripts/evaluate.sh rl_transformer_scaled "$OUT/predictions.csv"

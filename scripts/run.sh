#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

echo "[run] starting scaled chess puzzle reproduction"
rm -f scoring/scores.json
export PRETRAIN_STEPS="${PRETRAIN_STEPS:-600}"
export RL_STEPS="${RL_STEPS:-12}"
export SAMPLES="${SAMPLES:-32}"
export ENGINE_DEPTH="${ENGINE_DEPTH:-3}"
export METHOD_BATCH_SIZE="${METHOD_BATCH_SIZE:-8}"
export SUPERVISED_TEMPERATURE="${SUPERVISED_TEMPERATURE:-0.1}"
export FINAL_TEMPERATURE="${FINAL_TEMPERATURE:-0.05}"
export LICHESS_LIMIT="${LICHESS_LIMIT:-2048}"
export FINAL_POOL_MULTIPLIER="${FINAL_POOL_MULTIPLIER:-20}"

echo "[run] baseline: random_legal_baseline"
bash scripts/baseline.sh random_legal_baseline
echo "[run] method: rl_transformer_scaled"
bash scripts/method.sh outputs/method
echo "[run] comparing reproduced scores with paper reference"
python validate.py --compare
echo "[run] done"

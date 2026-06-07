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
export PRETRAIN_STEPS="${PRETRAIN_STEPS:-1800}"
export RL_STEPS="${RL_STEPS:-32}"
export SAMPLES="${SAMPLES:-64}"
export ENGINE_DEPTH="${ENGINE_DEPTH:-3}"
export METHOD_BATCH_SIZE="${METHOD_BATCH_SIZE:-8}"
export SUPERVISED_TEMPERATURE="${SUPERVISED_TEMPERATURE:-0.8}"
export FINAL_TEMPERATURE="${FINAL_TEMPERATURE:-0.8}"
export LICHESS_LIMIT="${LICHESS_LIMIT:-4096}"
export LICHESS_POSITION_MODE="${LICHESS_POSITION_MODE:-after_first_move}"
export FINAL_POOL_MULTIPLIER="${FINAL_POOL_MULTIPLIER:-12}"
export FINAL_MAX_CANDIDATES="${FINAL_MAX_CANDIDATES:-768}"
export QUALITY_SCAN_LIMIT="${QUALITY_SCAN_LIMIT:-3072}"
export QUALITY_REPLAY_LIMIT="${QUALITY_REPLAY_LIMIT:-64}"
export QUALITY_SUPERVISED_COPIES="${QUALITY_SUPERVISED_COPIES:-256}"
export QUALITY_FINETUNE_STEPS="${QUALITY_FINETUNE_STEPS:-300}"

echo "[run] baseline: random_legal_baseline"
bash scripts/baseline.sh random_legal_baseline
echo "[run] method: rl_transformer_scaled"
bash scripts/method.sh outputs/method
echo "[run] comparing reproduced scores with paper reference"
python validate.py --compare
echo "[run] done"

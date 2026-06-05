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

rm -f scoring/scores.json
export PRETRAIN_STEPS="${PRETRAIN_STEPS:-500}"
export RL_STEPS="${RL_STEPS:-8}"
export SAMPLES="${SAMPLES:-24}"
export ENGINE_DEPTH="${ENGINE_DEPTH:-3}"
export METHOD_BATCH_SIZE="${METHOD_BATCH_SIZE:-6}"
export SUPERVISED_TEMPERATURE="${SUPERVISED_TEMPERATURE:-0.2}"
export FINAL_TEMPERATURE="${FINAL_TEMPERATURE:-0.1}"

bash scripts/baseline.sh random_legal_baseline
bash scripts/method.sh outputs/method
python validate.py --compare

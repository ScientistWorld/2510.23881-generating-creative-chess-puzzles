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
export PRETRAIN_STEPS="${PRETRAIN_STEPS:-40}"
export RL_STEPS="${RL_STEPS:-2}"
export SAMPLES="${SAMPLES:-8}"
export ENGINE_DEPTH="${ENGINE_DEPTH:-1}"
export METHOD_BATCH_SIZE="${METHOD_BATCH_SIZE:-4}"

bash scripts/baseline.sh random_legal_baseline
bash scripts/method.sh outputs/method
python validate.py --compare

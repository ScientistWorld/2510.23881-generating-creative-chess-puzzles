#!/bin/bash
# Run the diversity-filter ablation and keep the canonical core scores intact.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

echo "[run] starting diversity-filter ablation"
export ENGINE_DEPTH="${ENGINE_DEPTH:-3}"
export SAMPLES="${SAMPLES:-64}"
export PRETRAIN_STEPS="${PRETRAIN_STEPS:-1800}"
export RL_STEPS="${RL_STEPS:-32}"
export METHOD_BATCH_SIZE="${METHOD_BATCH_SIZE:-16}"
export LICHESS_LIMIT="${LICHESS_LIMIT:-4096}"
export QUALITY_SCAN_LIMIT="${QUALITY_SCAN_LIMIT:-3072}"
export QUALITY_REPLAY_LIMIT="${QUALITY_REPLAY_LIMIT:-64}"
export QUALITY_SUPERVISED_COPIES="${QUALITY_SUPERVISED_COPIES:-8}"
export QUALITY_FINETUNE_STEPS="${QUALITY_FINETUNE_STEPS:-300}"
export FINAL_POOL_MULTIPLIER="${FINAL_POOL_MULTIPLIER:-8}"
export FINAL_MAX_CANDIDATES="${FINAL_MAX_CANDIDATES:-768}"

rm -f scoring/diversity_ablation_scores.json

bash scripts/ablation_diversity.sh

echo "[run] verifying canonical scores still validate"
python validate.py --compare
echo "[run] done"

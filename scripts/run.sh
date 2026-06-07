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
echo "[run] method: rl_transformer_scaled_seed13"
python -u method/train_rl.py \
  --out outputs/method_seed13 \
  --seed 13 \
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
  --quality-finetune-steps "$QUALITY_FINETUNE_STEPS"
echo "[run] evaluating supervised transformer seed13"
bash scripts/evaluate.sh supervised_transformer_seed13 outputs/method_seed13/supervised_predictions.csv
echo "[run] evaluating RL transformer seed13"
bash scripts/evaluate.sh rl_transformer_scaled_seed13 outputs/method_seed13/predictions.csv
echo "[run] comparing reproduced scores with paper reference"
python validate.py --compare
echo "[run] done"

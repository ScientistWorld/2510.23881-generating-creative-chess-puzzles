#!/bin/bash
# Continuation job: reuse the completed seed-13 checkpoint and try a wider
# paper-style final engine-ranked candidate selection. Canonical scores stay
# limited to methods listed in reference.json; auxiliary seed results are
# written under tmp/ for milestone assessment.

set -e

cd /home/user

export ENGINE_DEPTH="${ENGINE_DEPTH:-3}"
export SAMPLES="${SAMPLES:-64}"
export FINAL_TEMPERATURE="${FINAL_TEMPERATURE:-0.8}"
export AUX_POOL_MULTIPLIER="${AUX_POOL_MULTIPLIER:-64}"
export AUX_MAX_CANDIDATES="${AUX_MAX_CANDIDATES:-4096}"

echo "[run] validating existing canonical core-claim scores"
python validate.py --compare

echo "[run] wider seed13 rerank from existing checkpoint"
python -u method/rerank_checkpoint.py \
  --checkpoint outputs/method_seed13/checkpoint.pt \
  --out outputs/method_seed13_wide \
  --samples "$SAMPLES" \
  --engine-depth "$ENGINE_DEPTH" \
  --temperature "$FINAL_TEMPERATURE" \
  --pool-multiplier "$AUX_POOL_MULTIPLIER" \
  --max-candidates "$AUX_MAX_CANDIDATES"

echo "[run] scoring auxiliary seed13 wide rerank"
rm -f tmp/seed13_wide_scores.json
python eval/evaluate_outputs.py \
  --predictions outputs/method_seed13/supervised_predictions.csv \
  --method-name supervised_transformer \
  --max-depth "$ENGINE_DEPTH" \
  --scores tmp/seed13_wide_scores.json
python eval/evaluate_outputs.py \
  --predictions outputs/method_seed13_wide/predictions.csv \
  --method-name rl_transformer_scaled \
  --max-depth "$ENGINE_DEPTH" \
  --scores tmp/seed13_wide_scores.json

echo "[run] final canonical validation"
python validate.py --compare
echo "[run] done"

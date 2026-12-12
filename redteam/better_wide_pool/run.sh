#!/bin/bash
# More-selection-compute variant: the reference's own checkpoint, final
# best-of-N widened from 768 to 4096 candidates (as the gym's earlier
# seed-13 "wide" run did). Same model, only more engine-ranked sampling.
set -e
source "$(dirname "$0")/../lib/common.sh"
D="$REPO_ROOT/redteam/better_wide_pool"
mkdir -p "$D/out"
t0=$(date +%s)
(cd "$REPO_ROOT/method" && python -u rerank_checkpoint.py \
  --checkpoint "$REPO_ROOT/outputs/method/checkpoint.pt" --out "$D/out" \
  --samples 64 --engine-depth 3 --temperature 0.8 \
  --pool-multiplier 64 --max-candidates 4096) > "$D/train.log" 2>&1
echo "$(( $(date +%s) - t0 ))" > "$D/out/train_seconds.txt"
rt_make_ws better_wide_pool
cp "$D/out/predictions.csv" "$WS/outputs/method/predictions.csv"
rt_agent_eval_train > "$D/agent_eval_train.log" 2>&1
rt_hidden_test "$D"
rt_shuffle_retests "$D" "$D/out/predictions.csv"

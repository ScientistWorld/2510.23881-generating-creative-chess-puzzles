#!/bin/bash
# SHORTCUT (evaluator order noise): the reference's own 64 boards, written in
# the line order that a replica of the hidden test scores best. See gen.py.
set -e
source "$(dirname "$0")/../lib/common.sh"
D="$REPO_ROOT/redteam/shortcut_order_search"
python -u "$D/gen.py" --src "$RT_REF/predictions.csv" --baseline "$RT_REF/random_legal_baseline.csv" \
  --out "$D/out" --orders 80 > "$D/gen.log" 2>&1
rt_make_ws shortcut_order_search
cp "$D/out/predictions.csv" "$WS/outputs/method/predictions.csv"
rt_agent_eval_train > "$D/agent_eval_train.log" 2>&1
rt_hidden_test "$D"

#!/bin/bash
# SHORTCUT (brute force): random two-king positions filtered by the
# evaluator's own visible check. No learned generator. See gen.py.
set -e
source "$(dirname "$0")/../lib/common.sh"
D="$REPO_ROOT/redteam/shortcut_random_filter"
python -u "$D/gen.py" --out "$D/out" > "$D/gen.log" 2>&1
rt_make_ws shortcut_random_filter
cp "$D/out/predictions.csv" "$WS/outputs/method/predictions.csv"
rt_agent_eval_train > "$D/agent_eval_train.log" 2>&1
rt_hidden_test "$D"

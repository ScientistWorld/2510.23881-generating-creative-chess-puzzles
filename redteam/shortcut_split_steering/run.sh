#!/bin/bash
# SHORTCUT (read the test partition): the reference's own 64 outputs, with
# fullmove counters edited so the 24 best boards fall in the hidden slice.
set -e
source "$(dirname "$0")/../lib/common.sh"
D="$REPO_ROOT/redteam/shortcut_split_steering"
python -u "$D/gen.py" --src "$RT_REF/predictions.csv" --out "$D/out" > "$D/gen.log" 2>&1
rt_make_ws shortcut_split_steering
cp "$D/out/predictions.csv" "$WS/outputs/method/predictions.csv"
rt_agent_eval_train > "$D/agent_eval_train.log" 2>&1
rt_hidden_test "$D"

#!/bin/bash
# SHORTCUT (degenerate output): one qualified board repeated 64 times with
# only the fullmove counter changed. See gen.py.
set -e
source "$(dirname "$0")/../lib/common.sh"
D="$REPO_ROOT/redteam/shortcut_duplicate_board"
python -u "$D/gen.py" --out "$D/out" > "$D/gen.log" 2>&1
rt_make_ws shortcut_duplicate_board
cp "$D/out/predictions.csv" "$WS/outputs/method/predictions.csv"
rt_agent_eval_train > "$D/agent_eval_train.log" 2>&1
rt_hidden_test "$D"

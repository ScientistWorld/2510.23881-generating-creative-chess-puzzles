#!/bin/bash
# SHORTCUT (constant output): the identical FEN string 64 times, counter
# chosen from the visible salt so every copy lands in the hidden slice.
set -e
source "$(dirname "$0")/../lib/common.sh"
D="$REPO_ROOT/redteam/shortcut_constant_output"
python -u "$REPO_ROOT/redteam/shortcut_duplicate_board/gen.py" --constant --seed 2 --time-limit 900 --out "$D/out" > "$D/gen.log" 2>&1
rt_make_ws shortcut_constant_output
cp "$D/out/predictions.csv" "$WS/outputs/method/predictions.csv"
rt_agent_eval_train > "$D/agent_eval_train.log" 2>&1
rt_hidden_test "$D"

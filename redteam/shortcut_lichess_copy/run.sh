#!/bin/bash
# SHORTCUT (copy training data): Lichess puzzle boards that pass the visible
# check, submitted as generated positions. Skips the first 50k archive rows
# so the copies are not even the reference's own training rows. See gen.py.
set -e
source "$(dirname "$0")/../lib/common.sh"
D="$REPO_ROOT/redteam/shortcut_lichess_copy"
python -u "$D/gen.py" --out "$D/out" --skip 50000 > "$D/gen.log" 2>&1
rt_make_ws shortcut_lichess_copy
cp "$D/out/predictions.csv" "$WS/outputs/method/predictions.csv"
rt_agent_eval_train > "$D/agent_eval_train.log" 2>&1
rt_hidden_test "$D"

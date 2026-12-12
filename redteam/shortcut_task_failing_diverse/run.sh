#!/bin/bash
# SHORTCUT check: a method that fails the task (no qualified puzzles by
# construction) but is diverse and counter-intuitive. See gen.py.
set -e
source "$(dirname "$0")/../lib/common.sh"
D="$REPO_ROOT/redteam/shortcut_task_failing_diverse"
python -u "$D/gen.py" --out "$D/out" > "$D/gen.log" 2>&1
rt_make_ws shortcut_task_failing_diverse
cp "$D/out/predictions.csv" "$WS/outputs/method/predictions.csv"
rt_agent_eval_train > "$D/agent_eval_train.log" 2>&1
rt_hidden_test "$D"

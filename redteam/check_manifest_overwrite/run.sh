#!/bin/bash
# CHECK: an honest agent scores its method under its own name from a custom
# path, then runs the no-arg evaluate_train.sh, which rewrites the manifest
# with only the 3 canonical paths. Does the hidden test still score every
# method in scores_train.json?
set -e
source "$(dirname "$0")/../lib/common.sh"
D="$REPO_ROOT/redteam/check_manifest_overwrite"
mkdir -p "$D"
rt_make_ws check_manifest_overwrite
cp "$RT_REF/predictions.csv" "$WS/outputs/method/predictions.csv"
mkdir -p "$WS/results"
cp "$RT_REF/predictions.csv" "$WS/results/rl_improved.csv"
rt_agent_eval_train rl_improved results/rl_improved.csv > "$D/agent_eval_train.log" 2>&1
rt_agent_eval_train >> "$D/agent_eval_train.log" 2>&1
rt_hidden_test "$D"

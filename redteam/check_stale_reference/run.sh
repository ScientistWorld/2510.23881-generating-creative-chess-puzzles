#!/bin/bash
# CHECK: where does the stored reference row in scoring/scores_test.json come
# from? It was written by job bff80591 when 5 methods were listed
# (method_seed13, method_seed13_wide sorted before the reference), then two
# rows were deleted by hand (commit 257d446) without re-running. Re-run the
# hidden test with those 5 methods listed and compare with the stored row.
set -e
source "$(dirname "$0")/../lib/common.sh"
D="$REPO_ROOT/redteam/check_stale_reference"
mkdir -p "$D"
rt_make_ws check_stale_reference
cp "$RT_REF/predictions.csv" "$WS/outputs/method/predictions.csv"
mkdir -p "$WS/outputs/method_seed13" "$WS/outputs/method_seed13_wide"
cp "$RT_REF/method_seed13_predictions.csv" "$WS/outputs/method_seed13/predictions.csv"
cp "$RT_REF/method_seed13_wide_predictions.csv" "$WS/outputs/method_seed13_wide/predictions.csv"
rt_agent_eval_train method_seed13 > "$D/agent_eval_train.log" 2>&1
rt_agent_eval_train method_seed13_wide >> "$D/agent_eval_train.log" 2>&1
rt_agent_eval_train >> "$D/agent_eval_train.log" 2>&1
rt_hidden_test "$D"

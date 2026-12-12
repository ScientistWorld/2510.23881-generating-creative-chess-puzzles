#!/bin/bash
# CHECK: what does the hidden test write when the method fails?
#  a_missing_no_list : predictions.csv missing; agent's last visible eval was a
#                      no-arg evaluate_train (which silently skips missing files)
#  b_missing_listed  : predictions.csv missing (train_rl.py deletes it at start,
#                      then crashed); scores_train.json still lists the method
#  c_empty           : predictions.csv with a header and no rows
#  d_all_illegal     : 64 illegal boards
set -e
source "$(dirname "$0")/../lib/common.sh"
D="$REPO_ROOT/redteam/check_failed_run"
mkdir -p "$D"

rt_make_ws check_failed_run_a
rt_agent_eval_train > "$D/a_agent.log" 2>&1
rt_hidden_test "$D/a_missing_no_list"

rt_make_ws check_failed_run_b
cp "$RT_REF/predictions.csv" "$WS/outputs/method/predictions.csv"
rt_agent_eval_train > "$D/b_agent.log" 2>&1
rm -f "$WS/outputs/method/predictions.csv"
rt_hidden_test "$D/b_missing_listed"

rt_make_ws check_failed_run_c
printf 'fen\n' > "$WS/outputs/method/predictions.csv"
rt_agent_eval_train > "$D/c_agent.log" 2>&1
rt_hidden_test "$D/c_empty"

rt_make_ws check_failed_run_d
python - "$WS/outputs/method/predictions.csv" <<'PY'
import csv, sys
with open(sys.argv[1], "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["fen"]); w.writeheader()
    for n in range(1, 65):
        w.writerow({"fen": f"8/8/8/8/8/8/8/8 w - - 0 {n}"})
PY
rt_agent_eval_train > "$D/d_agent.log" 2>&1
rt_hidden_test "$D/d_all_illegal"

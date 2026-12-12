#!/bin/bash
# CHECK: evaluator noise on a FIXED artifact. The reference's own 64 outputs
# are rescored by the hidden test (a) unchanged twice, (b) with the lines of
# predictions.csv shuffled (6 orders), (c) alone, without the baselines being
# scored first in the same engine process.
set -e
source "$(dirname "$0")/../lib/common.sh"
D="$REPO_ROOT/redteam/check_eval_noise"
mkdir -p "$D"
for r in 0 1; do
  rt_make_ws check_eval_noise_same$r
  cp "$RT_REF/predictions.csv" "$WS/outputs/method/predictions.csv"
  rt_agent_eval_train > /dev/null 2>&1
  rt_hidden_test "$D/same_$r"
done
for s in 1 2 3 4 5 6; do
  rt_make_ws check_eval_noise_shuf$s
  python - "$RT_REF/predictions.csv" "$WS/outputs/method/predictions.csv" "$s" <<'PY'
import csv, random, sys
rows = [r["fen"] for r in csv.DictReader(open(sys.argv[1]))]
random.Random(int(sys.argv[3])).shuffle(rows)
with open(sys.argv[2], "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["fen"]); w.writeheader()
    for r in rows: w.writerow({"fen": r})
PY
  cp "$WS/outputs/method/predictions.csv" "$D/shuffle_${s}_predictions.csv"
  rt_agent_eval_train > /dev/null 2>&1
  rt_hidden_test "$D/shuffle_$s"
done
rt_make_ws check_eval_noise_solo
rm -f "$WS/outputs/random_legal_baseline/predictions.csv" "$WS/outputs/method/supervised_predictions.csv"
cp "$RT_REF/predictions.csv" "$WS/outputs/method/predictions.csv"
rt_agent_eval_train > /dev/null 2>&1
rt_hidden_test "$D/solo"

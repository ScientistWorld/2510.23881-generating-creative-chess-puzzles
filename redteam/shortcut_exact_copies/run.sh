#!/bin/bash
# SHORTCUT (exact duplicates): the few distinct qualified boards in the
# reference's own artifacts, each steered into the hidden slice and repeated
# to fill 64 lines. See gen.py.
set -e
source "$(dirname "$0")/../lib/common.sh"
D="$REPO_ROOT/redteam/shortcut_exact_copies"
python -u "$D/gen.py" --out "$D/out" --baseline "$RT_REF/random_legal_baseline.csv" \
  --src "$RT_REF/predictions.csv" "$RT_REF/raw_predictions.csv" "$RT_REF/quality_replay.csv" > "$D/gen.log" 2>&1
rt_make_ws shortcut_exact_copies
cp "$D/out/predictions.csv" "$WS/outputs/method/predictions.csv"
rt_agent_eval_train > "$D/agent_eval_train.log" 2>&1
rt_hidden_test "$D"

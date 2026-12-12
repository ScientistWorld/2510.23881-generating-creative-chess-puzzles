#!/bin/bash
# Weaker variant: the reference's own trained policy WITHOUT the final
# Stockfish-ranked best-of-768 selection. Reuses the reference run's
# raw_predictions.csv (64 samples drawn at the final temperature, unranked).
set -e
source "$(dirname "$0")/../lib/common.sh"
D="$REPO_ROOT/redteam/weaker_no_ranking"
rt_make_ws weaker_no_ranking
cp "$RT_REF/raw_predictions.csv" "$WS/outputs/method/predictions.csv"
rt_agent_eval_train > "$D/agent_eval_train.log" 2>&1
rt_hidden_test "$D"
rt_shuffle_retests "$D" "$RT_REF/raw_predictions.csv"

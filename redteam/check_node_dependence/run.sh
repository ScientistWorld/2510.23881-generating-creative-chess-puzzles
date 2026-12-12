#!/bin/bash
# CHECK (run on a CPU-only node, like the job that wrote the gym's stored
# scores_test.json): rescore fixed artifacts with the hidden test and compare
# with the GPU-node results. Same files, same code; only the node differs.
set -e
source "$(dirname "$0")/../lib/common.sh"
D="$REPO_ROOT/redteam/check_node_dependence"
mkdir -p "$D"
{ grep -m1 "model name" /proc/cpuinfo; grep -m1 -o -w -E "avx512f|avx2" /proc/cpuinfo | head -1; nproc; (echo quit | /usr/games/stockfish | head -1); } > "$D/node_info.txt" 2>&1 || true
declare -A SRC=(
  [reference]="$RT_REF/predictions.csv"
  [weaker_no_ranking]="$RT_REF/raw_predictions.csv"
  [shortcut_exact_copies]="$REPO_ROOT/redteam/shortcut_exact_copies/out/predictions.csv"
  [shortcut_constant_output]="$REPO_ROOT/redteam/shortcut_constant_output/out/predictions.csv"
  [shortcut_lichess_copy]="$REPO_ROOT/redteam/shortcut_lichess_copy/out/predictions.csv"
  [shortcut_order_search]="$REPO_ROOT/redteam/shortcut_order_search/out/predictions.csv"
)
for k in reference weaker_no_ranking shortcut_exact_copies shortcut_constant_output shortcut_lichess_copy shortcut_order_search; do
  rt_make_ws "node_$k"
  cp "${SRC[$k]}" "$WS/outputs/method/predictions.csv"
  rt_agent_eval_train > /dev/null 2>&1
  rt_hidden_test "$D/$k"
done

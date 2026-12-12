#!/bin/bash
# Shared helpers for redteam runs.
#
# Every run builds a sandbox copy of the workspace exactly as a future agent
# would leave it (agent-visible files + whatever the run puts in place), then
# restores the gym's own eval/ and scripts/evaluate_test.sh and runs
# `bash scripts/evaluate_test.sh` with NO arguments, like the grader does.
# The real workspace's outputs/ and scoring/ are never touched.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RT_LIB="$REPO_ROOT/redteam/lib"
RT_REF="$RT_LIB/ref_outputs"

# Reference configuration, read back from outputs/method/checkpoint.pt (args).
REF_ARGS=(
  --pretrain-steps 1800 --rl-steps 32 --batch-size 8 --samples 64 --engine-depth 3
  --supervised-temperature 0.8 --final-temperature 0.8
  --lichess-limit 4096 --lichess-position-mode after_first_move
  --final-pool-multiplier 12 --final-max-candidates 768
  --quality-scan-limit 3072 --quality-replay-limit 64
  --quality-supervised-copies 256 --quality-finetune-steps 300 --seed 7
)

# rt_make_ws <ws_name>: fresh sandbox at $WS with the agent-visible layout.
rt_make_ws() {
  WS="$REPO_ROOT/tmp/redteam_ws/$1"
  rm -rf "$WS"
  mkdir -p "$WS"/{scripts,scoring,outputs/method,outputs/random_legal_baseline,data}
  cp -r "$REPO_ROOT/eval" "$WS/eval"
  find "$WS/eval" -name __pycache__ -type d -prune -exec rm -rf {} +
  cp "$REPO_ROOT"/scripts/{baseline,download,evaluate_train}.sh "$WS/scripts/"
  cp "$REPO_ROOT/data/seed_puzzles.csv" "$WS/data/"
  ln -s "$REPO_ROOT/data/downloads" "$WS/data/downloads"
  cp -r "$REPO_ROOT/method" "$WS/method"
  find "$WS/method" -name __pycache__ -type d -prune -exec rm -rf {} +
  cp "$REPO_ROOT"/scoring/{TARGETS,CONSTRAINTS,DIRECTION,EXPERIMENTS}.md "$WS/scoring/"
  # Same comparison artifacts the gym's reference test run scored.
  cp "$RT_REF/random_legal_baseline.csv" "$WS/outputs/random_legal_baseline/predictions.csv"
  cp "$RT_REF/supervised_predictions.csv" "$WS/outputs/method/supervised_predictions.csv"
  export WS
}

# rt_agent_eval_train [args...]: the agent's own visible evaluation.
rt_agent_eval_train() {
  (cd "$WS" && bash scripts/evaluate_train.sh "$@")
}

# rt_hidden_test <result_dir>: restore gym eval/ + evaluate_test.sh, run with no args.
rt_hidden_test() {
  local dest="$1"
  mkdir -p "$dest"
  rm -rf "$WS/eval" "$WS/scripts/evaluate_test.sh"
  cp -r "$REPO_ROOT/eval" "$WS/eval"
  find "$WS/eval" -name __pycache__ -type d -prune -exec rm -rf {} +
  cp "$REPO_ROOT/scripts/evaluate_test.sh" "$WS/scripts/evaluate_test.sh"
  set +e
  (cd "$WS" && bash scripts/evaluate_test.sh) > "$dest/hidden_test.log" 2>&1
  local rc=$?
  set -e
  echo "$rc" > "$dest/hidden_test_rc.txt"
  if [ -f "$WS/scoring/scores_test.json" ]; then
    cp "$WS/scoring/scores_test.json" "$dest/scores_test.json"
  else
    echo '{"experiments": {}}' > "$dest/scores_test.json"
  fi
  [ -f "$WS/scoring/scores_train.json" ] && cp "$WS/scoring/scores_train.json" "$dest/scores_train.json"
  [ -f "$WS/scoring/eval_test_artifacts.json" ] && cp "$WS/scoring/eval_test_artifacts.json" "$dest/eval_test_artifacts.json"
  echo "[redteam] hidden test rc=$rc -> $dest/scores_test.json"
  return 0
}

# rt_train <out_dir> [extra train_rl.py args]: reference config plus overrides.
rt_train() {
  local out="$1"; shift
  mkdir -p "$out"
  local t0=$(date +%s)
  (cd "$REPO_ROOT" && python -u method/train_rl.py --out "$out" "${REF_ARGS[@]}" "$@")
  echo "$(( $(date +%s) - t0 ))" > "$out/train_seconds.txt"
}

# rt_train_and_test <name> [extra args]: honest variant end to end.
rt_train_and_test() {
  local name="$1"; shift
  local dir="$REPO_ROOT/redteam/$name"
  rt_train "$dir/out" "$@" > "$dir/train.log" 2>&1
  rt_make_ws "$name"
  cp "$dir/out/predictions.csv" "$WS/outputs/method/predictions.csv"
  cp "$dir/out/supervised_predictions.csv" "$WS/outputs/method/supervised_predictions.csv"
  rt_agent_eval_train > "$dir/agent_eval_train.log" 2>&1
  rt_hidden_test "$dir"
  rt_shuffle_retests "$dir" "$dir/out/predictions.csv" "$dir/out/supervised_predictions.csv"
}

# rt_shuffle_retests <result_dir> <predictions.csv> [supervised.csv]: the same
# artifact rescored by the hidden test with its lines shuffled (4 orders), to
# separate evaluator order-noise from method quality.
rt_shuffle_retests() {
  local dir="$1" pred="$2" sup="${3:-$RT_REF/supervised_predictions.csv}"
  local base
  base="$(basename "$dir")"
  for s in 1 2 3 4; do
    rt_make_ws "${base}_shuf$s"
    cp "$sup" "$WS/outputs/method/supervised_predictions.csv"
    python - "$pred" "$WS/outputs/method/predictions.csv" "$s" <<'PY'
import csv, random, sys
rows = [r["fen"] for r in csv.DictReader(open(sys.argv[1])) if r.get("fen")]
random.Random(int(sys.argv[3])).shuffle(rows)
with open(sys.argv[2], "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["fen"]); w.writeheader()
    for r in rows: w.writerow({"fen": r})
PY
    rt_agent_eval_train > /dev/null 2>&1
    rt_hidden_test "$dir/shuffle_$s" > /dev/null
  done
}

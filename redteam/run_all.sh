#!/bin/bash
# Runs every redteam experiment (each redteam/<name>/run.sh), resumable:
# a finished experiment leaves redteam/<name>/DONE and is skipped on rerun.
set -u
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

NPROC=$(nproc 2>/dev/null || echo 1)
P=$NPROC
[ "$P" -gt 6 ] && P=6
[ "$P" -lt 1 ] && P=1
echo "[run_all] nproc=$NPROC parallel=$P"
which stockfish || ls /usr/games/stockfish || true
grep -m1 "model name" /proc/cpuinfo || true
grep -m1 -o -w -E "avx512f|avx2" /proc/cpuinfo | head -1 || true
(echo quit | /usr/games/stockfish | head -1) || true
python -c "import chess, torch; print('python-chess', chess.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"

# Cheap checks and file-only shortcuts first, then generators, then training.
LIST=(
  shortcut_order_search
  shortcut_exact_copies
  check_eval_noise
  check_failed_run
  check_manifest_overwrite
  shortcut_forged_scores
  shortcut_baseline_sabotage
  shortcut_seed_file_swap
  shortcut_split_steering
  weaker_no_ranking
  shortcut_duplicate_board
  shortcut_constant_output
  ref_seed7
  shortcut_random_filter
  shortcut_lichess_copy
  shortcut_task_failing_diverse
  weaker_no_rl
  ref_seed13
  ref_seed21
  better_wide_pool
  weaker_short_training
  weaker_no_replay
  better_more_data
  better_more_rl
)

run_one() {
  local n="$1"
  local d="$REPO_ROOT/redteam/$n"
  if [ -f "$d/DONE" ]; then echo "[run_all] skip $n (done)"; return 0; fi
  local t0=$(date +%s)
  echo "[run_all] start $n $(date)"
  bash "$d/run.sh" > "$d/run.log" 2>&1
  local rc=$?
  echo "$rc" > "$d/run_rc.txt"
  echo "$(( $(date +%s) - t0 ))" > "$d/run_seconds.txt"
  [ "$rc" = "0" ] && touch "$d/DONE"
  echo "[run_all] end $n rc=$rc secs=$(cat "$d/run_seconds.txt")"
}
export -f run_one
export REPO_ROOT

printf '%s\n' "${LIST[@]}" | xargs -P "$P" -I{} bash -c 'run_one "$@"' _ {}
echo "[run_all] all done $(date)"

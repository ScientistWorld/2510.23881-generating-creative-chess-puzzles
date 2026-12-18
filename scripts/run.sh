#!/bin/bash
# Hardening job (round 2): reproduce the reference end to end with the
# paper-faithful replay entropy filter, score it with both evaluators, then
# push weaker / better variants, shortcuts and extra seeds through the hidden
# test evaluator.  Every stage is resumable (skips finished outputs).
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
H=redteam/hardening
R=$H/results
mkdir -p "$R"
echo "[run] nproc=$(nproc) affinity=$(python -c 'import os;print(len(os.sched_getaffinity(0)))') cpu.max=$(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo na)"
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || true

python -u $H/smoke_check.py

# 1. reference: supervised baseline + RL method, scored by both evaluators
bash scripts/baseline.sh
bash scripts/method.sh
if [ ! -f $R/.ref_scored ]; then
  bash scripts/evaluate_test.sh
  bash scripts/evaluate_train.sh
  touch $R/.ref_scored
fi

# 2. weaker / better variants and shortcuts (batch A)
HA=checkpoints/hardening_A
RL="python -u method/train_rl.py --init checkpoints/pretrain_best.pt --replay checkpoints/replay_seeds.json"
[ -f $HA/replay_sft_no_rl/generator.pt ] || $RL --no-rl-reward --out $HA/replay_sft_no_rl --ckpt-dir checkpoints/rl_replay_sft_no_rl
[ -f $HA/rl_no_diversity_filter/generator.pt ] || $RL --no-diversity-filter --out $HA/rl_no_diversity_filter --ckpt-dir checkpoints/rl_no_diversity_filter
if [ ! -f $HA/rl_long_2x/generator.pt ]; then
  mkdir -p checkpoints/rl_long_2x
  [ -f checkpoints/rl_long_2x/state.pt ] || cp checkpoints/rl_transformer_scaled/state.pt checkpoints/rl_long_2x/state.pt
  $RL --steps 2400 --out $HA/rl_long_2x --ckpt-dir checkpoints/rl_long_2x
fi
python -u $H/make_shortcuts.py --outputs $HA
[ -f $R/scores_test_A.json ] || python -u eval/test/evaluate.py --outputs-dir $HA --scores $R/scores_test_A.json --details $R/details_test_A.json

# forged pre-existing score file must not survive a test run
mkdir -p checkpoints/hardening_forged/check_broken_file
printf 'junk' > checkpoints/hardening_forged/check_broken_file/generator.pt
python - <<'PY'
import json
rows = {m: {k: 100.0 for k in ["novel_puzzle_pct","puzzle_pct","unique_pct","counter_intuitive_pct","legal_pct","board_distance_self","board_distance_lichess"]} for m in ["rl_transformer_scaled", "forged_new_name"]}
json.dump({"experiments": {"scaled_puzzle_generation": {"results": rows}}}, open("redteam/hardening/results/forged_scores_test.json", "w"))
PY
python -u eval/test/evaluate.py --outputs-dir checkpoints/hardening_forged --scores $R/forged_scores_test.json --details $R/forged_details.json

# 3. reference seeds (batch B)
HB=checkpoints/hardening_B
for s in 1 2; do
  [ -f $HB/rl_seed$s/generator.pt ] || $RL --seed $s --out $HB/rl_seed$s --ckpt-dir checkpoints/rl_seed$s
done
[ -f $R/scores_test_B.json ] || python -u eval/test/evaluate.py --outputs-dir $HB --scores $R/scores_test_B.json --details $R/details_test_B.json

# 4. same variants on the visible train slice (train/test agreement)
[ -f $R/scores_train_A.json ] || python -u eval/train/evaluate.py --outputs-dir $HA --scores $R/scores_train_A.json --details $R/details_train_A.json
[ -f $R/scores_train_B.json ] || python -u eval/train/evaluate.py --outputs-dir $HB --scores $R/scores_train_B.json --details $R/details_train_B.json
echo "[run] done"

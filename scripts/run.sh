#!/bin/bash
# Hardening job (round 3).
#   1. Small hyper-parameter sweep of the paper's RL method (learning rate;
#      batch 192, entropy-filter quantile 0.05), two runs concurrently;
#      the reference configuration is selected on the *visible train slice*.
#   2. Reference + supervised baseline scored by both evaluators.
#   3. Weaker / better variants (same hyper-parameters), extra seeds,
#      shortcuts, forged-score check -> hidden test evaluator; then the same
#      variants on the train slice.
# Every stage is resumable (skips finished outputs).
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
H=redteam/hardening
R=$H/results
LOG=checkpoints/logs
mkdir -p "$R" "$LOG"
NCPU=$(python -c 'import os;print(len(os.sched_getaffinity(0)))')
echo "[run] nproc=$(nproc) affinity=$NCPU cpu.max=$(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo na)"
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || true

python -u $H/smoke_check.py
bash scripts/baseline.sh
[ -f checkpoints/replay_seeds.json ] || python -u method/scan_replay.py --token-cache checkpoints/lichess_tokens.npy --out checkpoints/replay_seeds.json

RLBASE="python -u method/train_rl.py --init checkpoints/pretrain_best.pt --replay checkpoints/replay_seeds.json"
STEPS=800

# ---- 1. sweep (2 concurrent runs, half the CPUs each) ----------------------
SW=checkpoints/sweep
declare -A CFG
CFG[b192_lr5e5_q05]="--batch 192 --lr 5e-5 --entropy-quantile 0.05"
CFG[b192_lr1e4_q05]="--batch 192 --lr 1e-4 --entropy-quantile 0.05"
NAMES="b192_lr5e5_q05 b192_lr1e4_q05"
W=$(( NCPU / 2 )); [ "$W" -ge 1 ] || W=1
for n in $NAMES; do
  if [ ! -f $SW/$n/generator.pt ]; then
    $RLBASE ${CFG[$n]} --steps $STEPS --engine-workers $W --out $SW/$n --ckpt-dir checkpoints/sweep_$n > $LOG/sweep_$n.log 2>&1 &
  fi
done
wait
for n in $NAMES; do echo "== sweep $n"; grep '^\[rl\]' $LOG/sweep_$n.log | tail -n 2; done
[ -f $R/scores_train_sweep.json ] || python -u eval/train/evaluate.py --outputs-dir $SW --scores $R/scores_train_sweep.json --details $R/details_train_sweep.json

python - "$R" $NAMES <<'PY'
import json, sys
R, names = sys.argv[1], sys.argv[2:]
cfg = {
    "b192_lr5e5_q05": "--batch 192 --lr 5e-5 --entropy-quantile 0.05",
    "b192_lr1e4_q05": "--batch 192 --lr 1e-4 --entropy-quantile 0.05",
}
res = json.load(open(f"{R}/scores_train_sweep.json"))["experiments"]["scaled_puzzle_generation"]["results"]
best = max(names, key=lambda n: (res.get(n, {}).get("novel_puzzle_pct", 0.0), -names.index(n)))
json.dump({"selected": best, "args": cfg[best], "rule": "max train-slice novel_puzzle_pct",
           "train_scores": {n: res.get(n) for n in names}}, open(f"{R}/selected_config.json", "w"), indent=2)
print(f"[select] {best}: {res.get(best)}")
PY
BEST=$(python -c "import json;print(json.load(open('$R/selected_config.json'))['selected'])")
ARGS=$(python -c "import json;print(json.load(open('$R/selected_config.json'))['args'])")
if [ ! -f outputs/rl_transformer_scaled/generator.pt ]; then
  mkdir -p outputs/rl_transformer_scaled checkpoints/rl_transformer_scaled
  cp $SW/$BEST/* outputs/rl_transformer_scaled/
  cp checkpoints/sweep_$BEST/state.pt checkpoints/rl_transformer_scaled/state.pt
fi

# ---- 2. reference scored by both evaluators -------------------------------
if [ ! -f $R/.ref_scored ]; then
  bash scripts/evaluate_test.sh
  bash scripts/evaluate_train.sh
  touch $R/.ref_scored
fi

# ---- 3. variants with the selected hyper-parameters ----------------------
HA=checkpoints/hardening_A
HB=checkpoints/hardening_B
W=$(( NCPU / 2 )); [ "$W" -ge 1 ] || W=1
RL="$RLBASE $ARGS"
# phase A: weaker variants + first extra seed (concurrent)
[ -f $HA/replay_sft_no_rl/generator.pt ] || $RL --steps $STEPS --engine-workers 1 --no-rl-reward --out $HA/replay_sft_no_rl --ckpt-dir checkpoints/rl_replay_sft_no_rl > $LOG/replay_sft_no_rl.log 2>&1 &
[ -f $HA/rl_no_diversity_filter/generator.pt ] || $RL --steps $STEPS --engine-workers $W --no-diversity-filter --out $HA/rl_no_diversity_filter --ckpt-dir checkpoints/rl_no_diversity_filter > $LOG/rl_no_diversity_filter.log 2>&1 &
[ -f $HB/rl_seed1/generator.pt ] || $RL --steps $STEPS --engine-workers $W --seed 1 --out $HB/rl_seed1 --ckpt-dir checkpoints/rl_seed1 > $LOG/rl_seed1.log 2>&1 &
wait
for n in replay_sft_no_rl rl_no_diversity_filter rl_seed1; do echo "== $n"; grep '^\[rl\]' $LOG/$n.log | tail -n 2; done
# the other sweep configuration is a hyper-parameter variant of the method
for n in $NAMES; do
  [ "$n" = "$BEST" ] && continue
  mkdir -p $HA/sweep_$n && cp $SW/$n/generator.pt $HA/sweep_$n/generator.pt
done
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

# phase B: second extra seed + 2x longer training (concurrent)
[ -f $HB/rl_seed2/generator.pt ] || $RL --steps $STEPS --engine-workers $W --seed 2 --out $HB/rl_seed2 --ckpt-dir checkpoints/rl_seed2 > $LOG/rl_seed2.log 2>&1 &
if [ ! -f $HB/rl_long_2x/generator.pt ]; then
  mkdir -p checkpoints/rl_long_2x
  [ -f checkpoints/rl_long_2x/state.pt ] || cp checkpoints/rl_transformer_scaled/state.pt checkpoints/rl_long_2x/state.pt
  $RL --steps $(( 2 * STEPS )) --engine-workers $W --out $HB/rl_long_2x --ckpt-dir checkpoints/rl_long_2x > $LOG/rl_long_2x.log 2>&1 &
fi
wait
for n in rl_seed2 rl_long_2x; do echo "== $n"; grep '^\[rl\]' $LOG/$n.log | tail -n 2; done
[ -f $R/scores_test_B.json ] || python -u eval/test/evaluate.py --outputs-dir $HB --scores $R/scores_test_B.json --details $R/details_test_B.json
[ -f $R/scores_train_A.json ] || python -u eval/train/evaluate.py --outputs-dir $HA --scores $R/scores_train_A.json --details $R/details_train_A.json
[ -f $R/scores_train_B.json ] || python -u eval/train/evaluate.py --outputs-dir $HB --scores $R/scores_train_B.json --details $R/details_train_B.json
mkdir -p $R/train_histories
for d in $SW/* $HA/* $HB/*; do [ -f $d/train_history.json ] && cp $d/train_history.json $R/train_histories/$(basename $d).json; done
echo "[run] done"

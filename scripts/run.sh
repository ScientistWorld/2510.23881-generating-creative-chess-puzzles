#!/bin/bash
# Reproduce the reference end to end (resumable: finished stages are skipped):
#   1. supervised generator on Lichess puzzle boards   -> outputs/supervised_transformer
#   2. replay scan + RL from puzzle feedback            -> outputs/rl_transformer_scaled
#   3. visible train-slice and hidden-test evaluation   -> scoring/scores_{train,test}.json
# On a fresh clone run scripts/download.sh first (login node, internet).
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
echo "[run] nproc=$(nproc) affinity=$(python -c 'import os;print(len(os.sched_getaffinity(0)))')"
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || true

bash scripts/baseline.sh
bash scripts/method.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh

# Hardening record (only where the saved variants/shortcuts exist): re-score
# them with the final evaluator so redteam/hardening/results matches it.
R=redteam/hardening/results
if [ -d checkpoints/hardening_A ]; then
  python -u eval/test/evaluate.py --outputs-dir checkpoints/hardening_A --scores $R/scores_test_A.json --details $R/details_test_A.json
fi
echo "[run] done"

#!/bin/bash
# The paper's method: RL from puzzle feedback on top of the supervised
# generator.  Requires scripts/baseline.sh to have run.
#   1. scan Lichess puzzles with the outcome reward to seed the replay buffer
#   2. critic-free PPO with diversity filtering, KL and replay (method/train_rl.py)
# Writes outputs/rl_transformer_scaled/generator.pt.  Extra args go to train_rl.py.
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
OUT="${OUT:-outputs/rl_transformer_scaled}"
CKPT_DIR="${CKPT_DIR:-checkpoints/rl_transformer_scaled}"
[ -f checkpoints/replay_seeds.json ] || python -u method/scan_replay.py --token-cache checkpoints/lichess_tokens.npy --out checkpoints/replay_seeds.json
if [ -f "$OUT/generator.pt" ]; then echo "[method] $OUT exists; skipping"; exit 0; fi
python -u method/train_rl.py --init checkpoints/pretrain_best.pt --replay checkpoints/replay_seeds.json \
  --out "$OUT" --ckpt-dir "$CKPT_DIR" "$@"

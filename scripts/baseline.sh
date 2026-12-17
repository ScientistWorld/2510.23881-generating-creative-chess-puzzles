#!/bin/bash
# Supervised baseline: the autoregressive board generator trained on Lichess
# puzzle boards only (no RL).  Writes outputs/supervised_transformer/generator.pt
# and checkpoints/pretrain_best.pt (the RL initialisation).
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
if [ -f outputs/supervised_transformer/generator.pt ] && [ -f checkpoints/pretrain_best.pt ]; then
  echo "[baseline] supervised generator exists; skipping"; exit 0
fi
python -u method/pretrain.py --out outputs/supervised_transformer --ckpt checkpoints/pretrain_best.pt \
  --token-cache checkpoints/lichess_tokens.npy "$@"

#!/bin/bash
# Download all data needed for this environment (idempotent).
#
# Estimated total download size: 0.89 GB
# Estimated disk usage after extraction: 0.89 GB (parquet is read directly)
#
# Data: the public Lichess puzzle database, pinned to a fixed revision of the
# Hugging Face mirror (Lichess/chess-puzzles, CC0).  The revision is pinned
# because the evaluators verify the files' sha256 before using them as the
# novelty reference; a different snapshot is rejected.
# No pretrained models are needed.  Stockfish comes from the container (apt).

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

REV=461725966ea46898ec6481372a6326de3281bfbd
BASE="https://huggingface.co/datasets/Lichess/chess-puzzles/resolve/$REV/data"
DEST=data/downloads/lichess_puzzles
mkdir -p "$DEST"

declare -A SHA=(
  [train-00000-of-00003.parquet]=5352e3bff4d6163851c07a0cc922b1ff72875cc6f75d994bdfc3272a37ca9e87
  [train-00001-of-00003.parquet]=e14fbdbe36691a075d3ee37673111d03d208c17d536b9d52142a8a7e1d7c0715
  [train-00002-of-00003.parquet]=9fa25137dae8918eeb132c4bb0aaff01b3c5525e6a45f6c06b01fd00a77f10f1
)

for f in "${!SHA[@]}"; do
  if [ -f "$DEST/$f" ] && echo "${SHA[$f]}  $DEST/$f" | sha256sum -c --status; then
    echo "[download] $f present (sha256 ok)"
    continue
  fi
  echo "[download] fetching $f"
  curl -L --fail --retry 3 -o "$DEST/$f.part" "$BASE/$f"
  echo "${SHA[$f]}  $DEST/$f.part" | sha256sum -c --status || { echo "[download] sha256 mismatch for $f"; exit 1; }
  mv "$DEST/$f.part" "$DEST/$f"
done
echo "[download] done"

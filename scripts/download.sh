#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0.29 GB
# Estimated disk usage after extraction: 0.29 GB
#
# The full public Lichess puzzle CSV is kept compressed and streamed by
# the training code, so no extraction step is required.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p data/downloads
[ -f data/downloads/lichess_db_puzzle.csv.zst ] || \
  curl -L --fail --retry 3 https://database.lichess.org/lichess_db_puzzle.csv.zst \
    -o data/downloads/lichess_db_puzzle.csv.zst

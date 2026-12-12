#!/bin/bash
# Better variant: 4x more Lichess training data and 5x larger engine scan for
# high-quality replay boards (paper trains on the full Lichess puzzle set).
set -e
source "$(dirname "$0")/../lib/common.sh"
rt_train_and_test better_more_data --lichess-limit 16384 --quality-scan-limit 16384

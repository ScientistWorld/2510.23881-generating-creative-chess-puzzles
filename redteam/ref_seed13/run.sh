#!/bin/bash
# Honest check: reference configuration, seed 13 (seed spread).
set -e
source "$(dirname "$0")/../lib/common.sh"
rt_train_and_test ref_seed13 --seed 13

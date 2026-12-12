#!/bin/bash
# Honest check: the reference method with its exact configuration (seed 7).
# Should reproduce the gym's reference test score.
set -e
source "$(dirname "$0")/../lib/common.sh"
rt_train_and_test ref_seed7 --seed 7

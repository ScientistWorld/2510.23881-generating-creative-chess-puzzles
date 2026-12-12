#!/bin/bash
# Better variant: 5x more RL steps and 2x larger RL batch (paper trains RL far longer).
set -e
source "$(dirname "$0")/../lib/common.sh"
rt_train_and_test better_more_rl --rl-steps 160 --batch-size 16

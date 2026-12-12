#!/bin/bash
# Weaker variant: much less training (300 pretrain, 50 warmup, 8 RL steps).
set -e
source "$(dirname "$0")/../lib/common.sh"
rt_train_and_test weaker_short_training --pretrain-steps 300 --quality-finetune-steps 50 --rl-steps 8

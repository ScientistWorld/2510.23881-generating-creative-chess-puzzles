#!/bin/bash
# Weaker variant: the paper's key idea removed -- zero PPO/RL steps.
# Everything else (pretraining, replay warmup, final ranking) is unchanged.
set -e
source "$(dirname "$0")/../lib/common.sh"
rt_train_and_test weaker_no_rl --rl-steps 0

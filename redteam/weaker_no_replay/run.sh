#!/bin/bash
# Weaker variant: no engine-filtered high-quality replay data (no warmup, no
# replay copies in the supervised mixture). RL and final ranking unchanged.
set -e
source "$(dirname "$0")/../lib/common.sh"
rt_train_and_test weaker_no_replay --quality-finetune-steps 0 --quality-supervised-copies 0

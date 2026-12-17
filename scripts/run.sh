#!/bin/bash
# TEMPORARY (redteam iteration): stale-reference check. Restored after.
set -e
cd /home/user
bash redteam/check_stale_reference/run.sh > redteam/check_stale_reference/run.log 2>&1
cat redteam/check_stale_reference/scores_test.json

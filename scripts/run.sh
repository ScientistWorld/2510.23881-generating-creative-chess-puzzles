#!/bin/bash
# TEMPORARY (redteam iteration): CPU-node rescoring check. Restored after.
set -e
cd /home/user
rm -f redteam/check_node_dependence/DONE
bash redteam/check_node_dependence/run.sh > redteam/check_node_dependence/run.log 2>&1
cat redteam/check_node_dependence/node_info.txt

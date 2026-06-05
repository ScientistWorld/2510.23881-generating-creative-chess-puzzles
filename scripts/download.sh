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
# Estimated total download size: 0 GB
# Estimated disk usage after extraction: 0 GB
#
# This scaled reproduction uses tracked seed data and has no external
# datasets or model weights to fetch. The script remains idempotent for
# future portability.

set -e

cd /home/user

mkdir -p data/downloads
echo "No external downloads are required for the scaled reproduction."

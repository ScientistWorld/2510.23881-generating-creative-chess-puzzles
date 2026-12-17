#!/bin/bash
# Hidden-test evaluator.  Takes no arguments: every subdirectory of outputs/
# is a submission (outputs/<method>/generator.pt) and is scored; the canonical
# reference slot outputs/rl_transformer_scaled is always scored (missing =>
# worst values).  scoring/scores_test.json is rewritten from scratch.
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
mkdir -p scoring
python eval/test/evaluate.py --outputs-dir outputs --scores scoring/scores_test.json --details scoring/eval_test_details.json
echo "[evaluate_test] wrote scoring/scores_test.json"

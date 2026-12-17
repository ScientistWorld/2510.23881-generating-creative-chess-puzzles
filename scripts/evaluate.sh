#!/bin/bash
# Standard evaluation: scores every generator under outputs/ with the visible
# protocol (eval/train/, the same procedure as the hidden test) and writes
# scoring/scores.json.  Submission format: outputs/<method>/generator.pt, a
# weights-only {"config", "state_dict"} checkpoint of the BoardGPT family
# (see briefing/evaluation.md).  Does not import method/.
#   ./scripts/evaluate.sh            # all methods
#   ./scripts/evaluate.sh my_method  # one method, merged into scores.json
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
mkdir -p scoring
if [ "$#" -gt 0 ]; then
  python eval/train/evaluate.py --outputs-dir outputs --scores scoring/scores.json --details scoring/eval_details.json --only "$@"
else
  python eval/train/evaluate.py --outputs-dir outputs --scores scoring/scores.json --details scoring/eval_details.json
fi
echo "[evaluate] wrote scoring/scores.json"

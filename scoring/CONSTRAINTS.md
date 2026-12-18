# Scientist Constraints

## Submission

- Submit `outputs/<method_name>/generator.pt`, a weights-only checkpoint for
  the fixed `BoardGPT` family (at most 16M parameters, config limits in
  `briefing/evaluation.md`). The evaluator does the sampling. Temperature,
  top-k, rejection or post-filtering at sampling time cannot be submitted, so
  every improvement has to live in the weights.
- Do not edit `eval/`, `scripts/evaluate_*.sh`, `scoring/reference.json`, or
  the pinned Lichess files. Score files are produced only by the evaluators.

## Data

- Training data is limited to the public Lichess puzzle archive fetched by
  `scripts/download.sh`. The same archive is the novelty reference, so
  copying its puzzles earns nothing. Do not add other puzzle or game
  databases, and do not add hand-curated board lists.
- Self-generated data (samples from your own models, checked by your own
  engine runs) is allowed.

## Engine use during training

- You may run Stockfish (or the protocol in `eval/train/evaluate.py`) during
  training, for example as a reward or a filter. That is what the reference
  does. Keep the total training-time engine budget within **2M board
  searches** at the evaluation depth (about 10× the reference, which uses
  about 0.2M: a 48k-board Lichess scan plus 800 steps of 192 samples), and
  report the number you used.
- Do not tune against the hidden test. Select checkpoints and
  hyper-parameters on the train slice (`scripts/evaluate_train.sh`).

## Compliance Checklist

- [ ] `outputs/<name>/generator.pt` loads with `torch.load(weights_only=True)` into `BoardGPT` within the limits.
- [ ] Trained only on the downloaded Lichess archive and self-generated data.
- [ ] Training-time engine searches ≤ 2M, and the number is reported.
- [ ] Scores come from `scripts/evaluate_train.sh` / `scripts/evaluate_test.sh` with `eval/` unmodified.

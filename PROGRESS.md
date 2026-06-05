# Progress

## What Works

Audited the inherited workspace and found only template scaffolding. Added a scaled implementation of the paper's actual computation: FEN tokenization, a decoder-only autoregressive transformer, supervised pretraining on seed puzzle positions, critic-free PPO-style outcome-reward updates, replay/diversity filtering, KL regularization, piece-count realism checks, random legal baseline generation, and an independent evaluator.

## Results

Job `a30fe6cf-cb1` built the container, installed dependencies, and generated baseline predictions, but failed inside `eval/chess_metrics.py` before method training because `score_to_win_chance` handled the wrong python-chess score type.

Job `d4c3ae63-fcd` completed the full pipeline and establishes `method_runs`. The random legal baseline scored `legal_pct=100.0`, `unique_pct=0.0`, `counter_intuitive_pct=100.0`, and `puzzle_pct=0.0` on 8 samples. The scaled RL transformer scored `legal_pct=20.0`, `unique_pct=0.0`, `counter_intuitive_pct=20.0`, and `puzzle_pct=0.0` on 10 scored outputs. These numbers are real evaluator outputs, but they do not support the core claim.

## Remaining

Run the stronger core-claim attempt: more supervised steps, deeper Stockfish search, persistent engine reuse, lower-temperature final sampling, and separate scoring for supervised versus RL outputs. Core claim requires the generated RL output to obtain a positive qualified-puzzle rate while preserving the legality/diversity constraints enough to be a non-trivial improvement over the random legal baseline.

## Issues

The exact Lichess Puzzler training scale and 200M parameter model are too large for a first smoke run and were not present in the inherited workspace. Stockfish and Python packages are installed through the container/setup scripts rather than assumed locally. The first job exposed a python-chess score conversion bug, now fixed. The second job showed the model runs but samples too many illegal FENs at smoke scale; the next iteration removes replay examples from final predictions and uses lower-temperature model-only samples.

## Deviations from Paper

The paper trains a 200M parameter transformer for 100k steps on 4.4M Lichess puzzles and evaluates one million samples. This workspace uses a much smaller transformer, a tracked tactical FEN seed set augmented with paper-style positive puzzle positions, fewer training/RL steps, fewer generated samples, and shallower Stockfish searches for an initial reproducible benchmark. The algorithmic structure is preserved: FEN sequence modeling, supervised pretraining, critic-free PPO-style updates, engine-based uniqueness/counter-intuitiveness reward, KL regularization, diversity filtering, and piece realism constraints.

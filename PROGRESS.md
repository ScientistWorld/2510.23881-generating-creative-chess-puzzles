# Progress

## What Works

Audited the inherited workspace and found only template scaffolding. Added a scaled implementation of the paper's actual computation: FEN tokenization, a decoder-only autoregressive transformer, supervised pretraining on seed puzzle positions, critic-free PPO-style outcome-reward updates, replay/diversity filtering, KL regularization, piece-count realism checks, random legal baseline generation, and an independent evaluator.

## Results

Job `a30fe6cf-cb1` built the container, installed dependencies, and generated baseline predictions, but failed inside `eval/chess_metrics.py` before method training because `score_to_win_chance` handled the wrong python-chess score type.

## Remaining

Rerun the smoke job after the evaluator fix. If successful, inspect `scoring/scores.json`, then increase sample count/RL steps or engine depth to test whether the scaled method supports the core claim over the random legal baseline.

## Issues

The exact Lichess Puzzler training scale and 200M parameter model are too large for a first smoke run and were not present in the inherited workspace. Stockfish and Python packages are installed through the container/setup scripts rather than assumed locally. The first job exposed a python-chess score conversion bug, now fixed.

## Deviations from Paper

The paper trains a 200M parameter transformer for 100k steps on 4.4M Lichess puzzles and evaluates one million samples. This workspace uses a much smaller transformer, a small tracked tactical FEN seed set, fewer training/RL steps, fewer generated samples, and shallower Stockfish searches for an initial reproducible benchmark. The algorithmic structure is preserved: FEN sequence modeling, supervised pretraining, critic-free PPO-style updates, engine-based uniqueness/counter-intuitiveness reward, KL regularization, diversity filtering, and piece realism constraints.

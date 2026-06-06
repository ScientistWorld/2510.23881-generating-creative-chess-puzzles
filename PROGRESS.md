# Progress

## What Works

Audited the inherited workspace and found only template scaffolding. Added a scaled implementation of the paper's actual computation: FEN tokenization, a decoder-only autoregressive transformer, supervised pretraining on seed puzzle positions, critic-free PPO-style outcome-reward updates, replay/diversity filtering, KL regularization, piece-count realism checks, random legal baseline generation, and an independent evaluator.

Continuation audit on 2026-06-06 found that the implementation is a recognizable scaled version of the paper's method rather than a surrogate, and `eval/` does not import from `method/`. The audit also found an important scoring bug: the critical-depth reward counted positions as counter-intuitive even when the shallowest Stockfish search already found the final move, which inflated the random baseline's counter-intuitive rate. This is now fixed by making depth-1 agreement produce zero critical-depth reward.

## Results

Job `a30fe6cf-cb1` built the container, installed dependencies, and generated baseline predictions, but failed inside `eval/chess_metrics.py` before method training because `score_to_win_chance` handled the wrong python-chess score type.

Job `d4c3ae63-fcd` completed the full pipeline and establishes `method_runs`. The random legal baseline scored `legal_pct=100.0`, `unique_pct=0.0`, `counter_intuitive_pct=100.0`, and `puzzle_pct=0.0` on 8 samples. The scaled RL transformer scored `legal_pct=20.0`, `unique_pct=0.0`, `counter_intuitive_pct=20.0`, and `puzzle_pct=0.0` on 10 scored outputs. These numbers are real evaluator outputs, but they do not support the core claim.

Cancelled job `3ac82c52-97b` after 40 minutes because it produced only the random baseline outputs and no method progress logs. The partial result is still useful: after fixing the critical-depth reward, the random legal baseline scored `counter_intuitive_pct=0.0` and `puzzle_pct=0.0` on 16 samples, confirming that the earlier 100% counter-intuitive baseline was an evaluator bug.

Cancelled job `79e182d4-66d` after 20 minutes because it again wrote only the random baseline score and never reached the method logs. The local artifact pattern indicates the baseline evaluator completed scoring, then did not return control to the shell. I patched Stockfish shutdown to use an explicit nonblocking close path, registered the atexit handler only once, explicitly close the engine after evaluation and method selection, and added phase logs around every script command.

Job `92400319-558` completed after the teardown fix and verified the full script path. It scored the random legal baseline, supervised transformer, and RL transformer in one run. The random baseline remained at `legal_pct=100.0`, `puzzle_pct=0.0`; both transformer outputs had `legal_pct=0.0` and `puzzle_pct=0.0`. This keeps the milestone at `method_runs`, not `core_claim`. The failure mode was malformed raw FEN text, so I replaced the method representation with a fixed 64-square board sequence plus side-to-move and added constrained token sampling over that representation.

Job `142f28bb-017` completed with the fixed board representation. PPO rollout legality improved substantially during training, reaching up to `legal_rate=0.75` in one batch, but the low-temperature final sampler collapsed to the repeated invalid board `8/8/8/8/8/8/8/6Kk b - - 0 1`. Final scores were still `legal_pct=0.0` and `puzzle_pct=0.0` for both supervised and RL outputs, so the result remains below `core_claim`.

Job `6ffc51cf-7ee` completed after adding minimum-material and king-adjacency constraints. This is the strongest run so far: `rl_transformer_scaled` reached `legal_pct=100.0`, `unique_pct=60.42`, `counter_intuitive_pct=10.42`, and `mean_counter_reward=0.021`, compared with supervised `legal_pct=72.92`, `unique_pct=4.17`, `counter_intuitive_pct=2.08`. However, `puzzle_pct` remained `0.0` because sampled positions were either unique or counter-intuitive, but not both. This is still `method_runs`, not `core_claim`.

Before the replay-assisted retry, local validation passed with the current artifacts: Python compilation, shell syntax checks, `git diff --check`, and `python validate.py --compare`. The comparison confirms the scorer is honest and that the remaining gap is the qualified-puzzle conjunction rather than legality, diversity, or evaluator wiring.

## Remaining

Run the high-quality replay retry with the corrected evaluator and fixed engine teardown: fixed-length board tokenization, constrained autoregressive sampling with minimum material and non-adjacent kings, real Lichess puzzle FEN streaming, bounded evaluator scan for qualified replay seeds, supervised oversampling of those seeds, persistent Stockfish, larger candidate pool, reward-ranked model samples, and separate scoring for supervised versus RL outputs. Core claim requires the generated RL output to obtain a positive qualified-puzzle rate while preserving legality/diversity constraints enough to be a non-trivial improvement over the random legal baseline.

## Issues

The exact Lichess Puzzler training scale and 200M parameter model are too large for a first smoke run and were not present in the inherited workspace. Stockfish and Python packages are installed through the container/setup scripts rather than assumed locally. The first job exposed a python-chess score conversion bug, now fixed. The second job showed the model runs but samples too many illegal FENs at smoke scale. The continuation audit found and fixed the critical-depth scoring bug described above, downloaded the public Lichess puzzle archive into `data/downloads/`, and added bounded streaming of real puzzle FENs. Two corrected-data attempts stalled after baseline scoring; the likely cause was Stockfish engine shutdown at process exit, now addressed with explicit engine cleanup and script-level phase logs. The first complete corrected-data run showed that unconstrained text FEN generation is too brittle at this scale, so the method now uses the paper's board-as-sequence framing more directly. Minimum-material and king constraints fixed final legality, but sparse binary reward still did not find the conjunction of uniqueness and counter-intuitiveness. The next run adds the paper's high-quality replay/data-mixture mechanism at bounded scale.

## Deviations from Paper

The paper trains a 200M parameter transformer for 100k steps on millions of Lichess puzzles and evaluates one million samples. This workspace uses a much smaller transformer, a bounded streamed subset of the public Lichess puzzle archive plus tracked tactical seed FENs, fewer training/RL steps, fewer generated samples, and shallower Stockfish searches for an initial reproducible benchmark. The algorithmic structure is preserved: board/FEN sequence modeling, supervised pretraining, critic-free PPO-style updates, engine-based uniqueness/counter-intuitiveness reward, KL regularization, diversity filtering, reward-ranked generated candidates, and piece realism constraints. The current tokenizer expands FEN piece placement to 64 square tokens plus side-to-move and decodes generated sequences back to canonical FEN to avoid syntax-only failures dominating small-scale runs.

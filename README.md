# Overview

This paper studies automated generation of creative chess puzzles. It defines machine-checkable puzzle quality metrics for legality, unique solution, novelty, diversity, and counter-intuitiveness, then trains FEN-sequence generative models on Lichess puzzles.

The main method starts with an autoregressive transformer and improves it using critic-free PPO with engine-based rewards. The paper reports that RL raises the rate of unique counter-intuitive puzzles from 0.22% for the supervised transformer to about 2.5%, while keeping generated positions diverse enough to avoid collapse.

---

# Problem Definition

## Research Question

Can an automated system generate legal chess positions that function as high-quality puzzles: a single best move is clearly better than alternatives, the winning idea is difficult to find by shallow search, and generated positions are novel and diverse rather than near-duplicates?

## Why It Matters

Chess puzzle supply normally depends on mining human games or manual composition. A successful generator would create a stream of engaging, unusual tactical positions while preserving objective solvability and avoiding repetitive or unrealistic boards.

## Success Criteria

A successful system should produce a higher fraction of qualified puzzles than simple game-position baselines, while maintaining high legality, a measurable unique-solution rate, counter-intuitive solutions, and nontrivial board diversity relative to the seed data and to its own outputs.

---

# Paper's Method

## Key Contribution

The paper trains discrete generative models for FEN chess positions and then improves an autoregressive transformer with reinforcement learning from machine feedback. The feedback rewards positions that pass engine-based uniqueness and counter-intuitiveness checks while preserving realism and diversity.

## Approach

Chess positions are represented as FEN token sequences using a 31-token chess vocabulary. A decoder-only causal transformer is trained from scratch on Lichess puzzle positions. The paper then applies a critic-free PPO-style update where the model samples complete positions, receives sparse outcome rewards, and updates token probabilities from Monte Carlo advantages.

The outcome reward gives +1 to generated boards that are legal, have a unique best move, and pass a counter-intuitiveness threshold based mainly on Stockfish critical depth. Illegal positions receive -2 and other legal positions receive 0. A KL penalty keeps the RL policy close to the supervised policy. Diversity filters require sufficient board/PV distance from accepted samples and enough sequence entropy, and a piece-count regularizer prevents unrealistic boards with more pieces than a normal chess set.

## Main Claims

Primary claim: RL from puzzle feedback substantially increases the rate of unique, counter-intuitive chess puzzles relative to a supervised transformer trained only on Lichess puzzles.

Secondary claims: the generated puzzles remain novel and diverse, preserve aesthetic themes despite not directly optimizing them, and expert raters judge curated generated puzzles as creative and enjoyable.

---

# Evaluation

## Dataset

The original paper evaluates generated positions against the Lichess Puzzler dataset and Lichess game positions. This reproduction uses a small tracked seed set of legal tactical FEN positions for a scaled benchmark; future methods must write generated FEN strings to a CSV file with a `fen` column.

## Metrics

The evaluator computes:

- Legal percentage: generated FEN strings that parse as valid, non-terminal chess positions.
- Unique percentage: positions whose best move is sufficiently better than the second-best move under engine analysis.
- Counter-intuitive percentage: positions whose selected best move is found later by progressively deeper engine search, with the paper's critical-depth reward threshold.
- Puzzle percentage: positions satisfying both uniqueness and counter-intuitiveness.
- Board distance to seed and self: Levenshtein distance over board strings, measuring novelty and diversity.
- Mean counter-intuitiveness reward: average reward component over generated samples.

## Evaluation Protocol

Run `scripts/evaluate.sh <method_name> <predictions.csv>`. Evaluation code lives in `eval/` and does not import from `method/`, so any future method can be scored if it follows the same output format.

The scaled evaluator uses Stockfish if available, falling back to a deterministic material heuristic only for local smoke tests without Stockfish. Compute jobs install Stockfish in the container.

## Baselines

The included baseline samples legal positions from random chess games. The paper's primary baseline is a supervised chess-position generator trained on Lichess puzzles; the scaled reproduction reports the random legal baseline and the proposed RL generator through the same evaluator.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `method_runs` | **Status**: error
- **Working time**: 54m | **GPU**: 1.0h
- **Jobs**: 3 total (1 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 00:00] - none
- Audited inherited workspace and found no real method/eval implementation.
- Added scaled implementation and scripts, but no compute job has completed yet.

### [2026-06-05 08:20] - none
- First compute job built the container and generated baseline predictions.
- Job failed during evaluator score conversion before the method ran; fixed the evaluator and reduced smoke-run sample counts.

### [2026-06-05 08:17] - method_runs
- Smoke job `d4c3ae63-fcd` completed end-to-end in the container.
- The scaled autoregressive transformer plus critic-free PPO loop trained, generated outputs, and was scored by independent evaluation.
- The run did not support the core claim yet: `rl_transformer_scaled` produced `puzzle_pct=0.0`, so the next run increases pretraining, uses deeper Stockfish scoring, and reports supervised and RL outputs separately.

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `method_runs` | **Status**: error
- **Working time**: 30m | **GPU**: 1.0h
- **Jobs**: 3 total (1 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 00:00] - none
- Audited inherited workspace and found no real method/eval implementation.
- Added scaled implementation and scripts, but no compute job has completed yet.

### [2026-06-05 08:20] - none
- First compute job built the container and generated baseline predictions.
- Job failed during evaluator score conversion before the method ran; fixed the evaluator and reduced smoke-run sample counts.

### [2026-06-05 08:17] - method_runs
- Smoke job `d4c3ae63-fcd` completed end-to-end in the container.
- The scaled autoregressive transformer plus critic-free PPO loop trained, generated outputs, and was scored by independent evaluation.
- The run did not support the core claim yet: `rl_transformer_scaled` produced `puzzle_pct=0.0`, so the next run increases pretraining, uses deeper Stockfish scoring, and reports supervised and RL outputs separately.

</details>


---

# Reproduction Milestones

**Current: method_runs**

## Stop Justification
- Completed at milestone `method_runs`.

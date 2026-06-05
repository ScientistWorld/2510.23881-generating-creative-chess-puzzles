# Research Direction

## Research Problem

The benchmark asks how to generate chess puzzles that are objectively solvable, counter-intuitive under shallow versus deeper search, and diverse enough to be interesting rather than repetitive.

## Core Contribution

The paper's contribution is machine-feedback optimization of a discrete chess-position generator using engine-derived puzzle-quality signals. Future work should improve how generated chess positions are searched, filtered, trained, or rewarded under this same puzzle-generation framing.

## Approach Scope

In-bounds approaches may modify the generator architecture, sampling strategy, replay/diversity mechanism, reward shaping, or reinforcement-learning update, as long as generated chess positions remain the object being optimized and the evaluator's puzzle-quality metrics remain the target.

## Out of Bounds

Do not switch to hand-authored puzzle databases, hardcoded curated FEN lists, human-in-the-loop selection, or a solver that directly edits positions at evaluation time to satisfy the metric. Do not optimize for unrelated chess tasks such as move prediction accuracy or engine strength unless they are part of generating better puzzle positions.

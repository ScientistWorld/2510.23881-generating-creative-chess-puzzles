# Research Direction

## Research Problem

Generate chess positions that are objectively sound puzzles (a unique,
counter-intuitive solution), new (not copies or near-copies of known
puzzles), and diverse, at as high a rate per sample as possible.

## Core Contribution

Learning a puzzle generator from engine feedback. A generator first learns
the distribution of real puzzle positions, then is improved with
machine-checked signals of puzzle quality, while being kept away from
collapse onto a few boards and away from copying its training data.

## Approach Scope

In bounds: how the generator is trained (pre-training data and objective,
learning from engine-derived feedback, reward design, replay or
self-training schemes, novelty and diversity mechanisms, regularisation
towards a reference model, curricula, distillation), and the size and shape
of the model within the fixed family and parameter cap.

## Out of Bounds

Copying or lightly editing known puzzles, training on external puzzle
collections or hand-written board lists, modifying the evaluator or its
corpus, tuning on the hidden test, and spending engine search far beyond the
budget in `CONSTRAINTS.md`. Improvements to chess engines, or to move
prediction, are out of scope unless they serve generating better puzzle
positions.

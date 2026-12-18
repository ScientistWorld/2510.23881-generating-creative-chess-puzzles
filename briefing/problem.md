# Problem Definition

## Research Question

Can a learned generator of chess positions produce *creative puzzles* at a
useful rate? A generated board counts only if it is a real puzzle and is new:

- it is a legal, non-terminal position with a realistic material set (no more
  pieces of a kind than a normal chess set);
- it has a **unique** solution: the best move is clearly better than every
  alternative;
- the solution is **counter-intuitive**: a strong engine only settles on it
  after deeper search, or it gives up material;
- it is **novel**: it is not a copy or near-copy of a known Lichess puzzle, and
  not a near-copy of the generator's own other samples.

## Why It Matters

Puzzle supply normally comes from mining human games or from human
composers. A generator that turns out unusual, objectively sound tactical
positions would give an unlimited stream of fresh puzzles. A system that
only repeats or lightly edits known puzzles, or that collapses onto a few
good boards, does not solve that problem.

## What Is Being Optimised

The object being optimised is the **generator**, a probability distribution
over boards. The quantity of interest is the fraction of its samples that
are novel qualified puzzles, while the samples stay legal and diverse. The
starting point is the public Lichess puzzle archive (about 6.2M puzzle
positions), which can be used freely for training.

## Success Criteria

A better system yields a higher fraction of novel qualified puzzles per
sample than the supervised generator trained on Lichess puzzles alone. It
must do this without losing legality, collapsing onto near-duplicate boards,
or drifting towards copies of known puzzles.

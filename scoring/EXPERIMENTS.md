# Experiment Overview

## scaled_puzzle_generation

Asks whether a learned generator of chess positions can produce **novel,
creative puzzles** at a useful rate. Each submitted generator is sampled by
the evaluator, and its probes are checked by a fixed Stockfish protocol.

- **Benefit (primary):** the share of samples that are legal, realistic
  puzzles with a unique and counter-intuitive solution, and that are neither
  copies nor near-copies of known Lichess puzzles or of the generator's own
  other samples (`novel_puzzle_pct`).
- **Constraints:** samples must stay legal (`legal_pct`), and the puzzles must
  stay diverse and away from the training corpus
  (`board_distance_self`, `board_distance_lichess`). A generator that raises
  its puzzle count by repeating or lightly editing a few good boards, or by
  reproducing known puzzles, should not look better.
- **Diagnostics (not ranked):** the raw qualified-puzzle rate with copies
  included, and the separate rates of unique and counter-intuitive positions.
  They show where a generator loses puzzles, but they reward memorisation,
  so they carry no weight.

The comparison point is a supervised generator trained only on Lichess
puzzle boards, and the reference is the paper's approach at gym scale. The
paper's claim is that the reference produces clearly more novel puzzles
than the supervised generator, without losing legality or diversity.

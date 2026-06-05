# Problem Definition

## Research Question

Can an automated system generate legal chess positions that function as high-quality puzzles: a single best move is clearly better than alternatives, the winning idea is difficult to find by shallow search, and generated positions are novel and diverse rather than near-duplicates?

## Why It Matters

Chess puzzle supply normally depends on mining human games or manual composition. A successful generator would create a stream of engaging, unusual tactical positions while preserving objective solvability and avoiding repetitive or unrealistic boards.

## Success Criteria

A successful system should produce a higher fraction of qualified puzzles than simple game-position baselines, while maintaining high legality, a measurable unique-solution rate, counter-intuitive solutions, and nontrivial board diversity relative to the seed data and to its own outputs.

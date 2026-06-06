# Paper's Method

## Key Contribution

The paper trains discrete generative models for FEN chess positions and then improves an autoregressive transformer with reinforcement learning from machine feedback. The feedback rewards positions that pass engine-based uniqueness and counter-intuitiveness checks while preserving realism and diversity.

## Approach

Chess positions are represented as FEN token sequences using a 31-token chess vocabulary. A decoder-only causal transformer is trained from scratch on Lichess puzzle positions; for the public Lichess Puzzler archive this means applying the first listed solution move to the raw FEN, because the raw row is the board before the opponent's move. The paper then applies a critic-free PPO-style update where the model samples complete positions, receives sparse outcome rewards, and updates token probabilities from Monte Carlo advantages.

The outcome reward gives +1 to generated boards that are legal, have a unique best move, and pass a counter-intuitiveness threshold based mainly on Stockfish critical depth. Illegal positions receive -2 and other legal positions receive 0. A KL penalty keeps the RL policy close to the supervised policy. Diversity filters require sufficient board/PV distance from accepted samples and enough sequence entropy, and a piece-count regularizer prevents unrealistic boards with more pieces than a normal chess set.

## Main Claims

Primary claim: RL from puzzle feedback substantially increases the rate of unique, counter-intuitive chess puzzles relative to a supervised transformer trained only on Lichess puzzles.

Secondary claims: the generated puzzles remain novel and diverse, preserve aesthetic themes despite not directly optimizing them, and expert raters judge curated generated puzzles as creative and enjoyable.

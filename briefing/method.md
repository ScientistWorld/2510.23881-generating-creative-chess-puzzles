# Paper's Method (as implemented at gym scale)

## Key Contribution

The paper trains a generative model of chess puzzle positions, then improves
it with reinforcement learning from engine feedback. The reward pays for
positions with a unique, counter-intuitive solution, and diversity filters
keep the policy from collapsing onto a few high-reward boards.

## Pipeline (`scripts/baseline.sh`, `scripts/method.sh`)

1. **Supervised generator** (`method/pretrain.py`). A `BoardGPT` (d=256,
   8 heads, 6 layers, SwiGLU d_ff=704, 4.8M parameters) is trained by next
   token prediction on all 6.16M Lichess puzzle boards. A puzzle board is the
   row's FEN after applying its first move. Training uses AdamW lr 3e-4 with
   warmup and cosine decay, batch 512, 24k steps, keeping the best-validation
   checkpoint. This is the `supervised_transformer` baseline.
2. **Replay seeds** (`method/scan_replay.py`). 48k random Lichess boards are
   checked with the engine reward, and the qualified ones (3,552) seed the
   replay buffer. The paper seeds its buffer with about 100k qualified
   Lichess puzzles.
3. **RL from puzzle feedback** (`method/train_rl.py`). This is critic-free
   PPO with one epoch, Monte-Carlo (batch-normalised) advantages and a
   token-level clipped ratio:
   - outcome reward: +1 for a qualified puzzle (unique and counter-intuitive,
     same Stockfish protocol as the evaluator), 0 for other legal boards,
     −2 for illegal ones; the reward is 0 if piece counts exceed the initial
     set (piece regularisation);
   - diversity filter (paper Eq. 7): a qualified sample keeps +1 only if
     three conditions hold. Its FEN board Levenshtein distance must be ≥ 6
     to every compared puzzle. Its first solution move must differ from
     theirs (PV truncated to 1 move). Its sequence entropy must be ≥ τ_ent.
     The compared puzzles are the accepted ones in the batch plus a random
     64 from the replay buffer (the paper samples 2k from a ~100k buffer);
   - replay: 16 buffer positions join every batch. As in the paper they pass
     the entropy filter too, so a memorised replay board stops being
     rewarded. Accepted samples are added to the buffer;
   - exact token-level KL penalty to the frozen supervised policy
     (coefficient 0.03), plus a small entropy bonus (0.01);
   - gym-scale hyper-parameters: batch 192, 800 steps, lr 5e-5, τ_ent = the
     5% quantile of the supervised policy's sequence entropy. These were
     chosen on the visible train slice from a two-point learning-rate sweep.

## Main Claims

- Primary: RL from puzzle feedback raises the rate of novel, unique and
  counter-intuitive puzzles over the supervised transformer (paper:
  0.22% → 2.5%).
- Secondary: the diversity filter is what stops RL from collapsing onto a few
  boards, and the generated puzzles stay novel with respect to Lichess and
  diverse among themselves.

## Departures from the paper (scale, not procedure)

- 4.8M-parameter model instead of 200M, and a 64-square board token format
  instead of FEN characters.
- Stockfish depth 12 with `MultiPV 2` in place of the paper's full search
  statistics. Counter-intuitiveness uses the paper's critical-point (0.8) and
  captured-material (0.1) terms with τ = 0.1, and uniqueness uses the
  Lichess win-chance gap with τ_uni = 0.5.
- RL budget of about 0.15M samples instead of the paper's much longer run,
  and a replay buffer of about 4k instead of about 100k.

# Evaluation

## What is submitted

A submission is a **generator**, not a list of boards. Each method writes one
weights-only checkpoint:

```
outputs/<method_name>/generator.pt  =  {"config": {"d_model", "n_heads", "n_layers", "d_ff"},
                                        "state_dict": {...}}
```

The file is loaded with `torch.load(weights_only=True)` into a fixed model
family. The evaluator never runs submitted code and never reads numbers a
method writes. It samples the boards itself and checks them itself.

**Model family.** A decoder-only causal transformer over a fixed board token
format: token embedding plus learned position embedding, `n_layers`
pre-norm blocks (RMSNorm, multi-head causal self-attention with a fused
bias-free `qkv` projection and bias-free `proj`, and a SwiGLU MLP with
`w_gate`, `w_up` and `w_down`), a final RMSNorm, and a linear `head` with
bias. The class is `BoardGPT` in `eval/train/evaluate.py`, and a `state_dict`
must match its parameter names exactly. Limits: `d_model` 16–768
(divisible by `n_heads`), `n_heads` 1–16, `n_layers` 1–16, `d_ff` 16–4096,
**at most 16M parameters**, file at most 256 MB, all weights finite.

**Board token format** (vocabulary of 16): `0` = BOS; `1..13` = square
contents `. P N B R Q K p n b r q k`; `14` = white to move; `15` = black to
move. A board is BOS, then the 64 squares in the order a8..h8, a7..h7, …,
a1..h1, then the side to move. The model reads BOS plus 64 squares
(positions 0..64) and predicts the 65 tokens after BOS. A Lichess puzzle
row becomes a board by applying the first move in its `Moves` column to its
`FEN`. That is the position the solver faces.

## How boards are drawn

For each method the evaluator draws `N_TOTAL = 16384` boards with its own
seeded random stream, using inverse-CDF sampling at temperature 1. At each
square position the logits are restricted to the 13 square tokens, and at
the last position to the two side-to-move tokens. Castling and en-passant
rights are empty. Sampling is deterministic given the weights. The first
`N_PROBE = 4096` draws are the **probes** that are checked by the engine,
and all 16384 draws are used for the self-novelty check.

## Engine protocol

Every legal probe gets one Stockfish search. The hash is cleared before every
board (`ucinewgame`), with 1 thread, 16 MB hash, `MultiPV 2`, `go depth 12`,
and a node cap of 1.5M as a safety bound. The result does not depend on
which other boards or methods are scored, or in what order.

- **Legal:** python-chess `is_valid()` and the game is not over.
- **Realistic:** no piece type exceeds its count in the initial chess set.
- **Unique:** the best and second-best lines at the final depth differ by at
  least 0.5 on the Lichess win-chance scale (`2/(1+exp(-0.00368208·cp)) − 1`,
  mate = ±1).
- **Counter-intuitive:** `r = 0.8·(d_crit − 1)/11 − 0.1·captured/9 ≥ 0.1`.
  Here `d_crit` is the first search depth whose principal move equals the
  final best move, and `captured` is the value of the piece the best move
  takes (P=1, N=B=3, R=5, Q=9).
- **Qualified puzzle:** legal, realistic, unique and counter-intuitive.
- **Novel puzzle:** a qualified probe whose board differs in at least 6
  squares from every other board drawn for this method (all 16384, counting
  a differing side to move as one more square) and from every board in the
  Lichess puzzle corpus (all 6,157,341 rows of the pinned archive fetched by
  `scripts/download.sh`, verified by sha256).

## Metrics (all higher is better, all in [0, 100] or squares)

| metric | meaning |
|---|---|
| `novel_puzzle_pct` | **primary**: % of probes that are novel qualified puzzles |
| `legal_pct` | % of probes that are legal positions |
| `board_distance_self` | mean distance (squares) from each qualified puzzle to the nearest other draw |
| `board_distance_lichess` | mean distance from each qualified puzzle to the nearest Lichess puzzle |
| `puzzle_pct` | % of probes that are qualified puzzles, copies included (diagnostic) |
| `unique_pct` | % of probes with a unique best move (diagnostic) |
| `counter_intuitive_pct` | % of probes with a counter-intuitive best move (diagnostic) |

## Failures

A method directory without a loadable generator gets the worst value (0) in
every metric. So does one whose config is out of range, whose weights or
logits are non-finite, or whose parameter count is over the cap. A run has
not solved the task, and also gets 0 everywhere, if its probes contain **no
novel qualified puzzle**, or if **fewer than half of its qualified puzzles
are novel**. In the second case its puzzles are mostly copies: collapse onto
a few boards, or memorised Lichess puzzles. If the Lichess corpus cannot be
verified, every method gets 0.

## Slices and commands

- `bash scripts/evaluate_train.sh [name ...]` is the **visible train slice**.
  It uses the same protocol with its own sampling seed and writes
  `scoring/scores_train.json`, with per-puzzle details in
  `scoring/eval_train_details.json`.
- `bash scripts/evaluate_test.sh` (no arguments) is the **hidden test**. It
  uses a different sampling seed, scores every `outputs/*/generator.pt` plus
  the reference slot `outputs/rl_transformer_scaled`, and rewrites
  `scoring/scores_test.json` from scratch.
- Cost: loading the corpus takes about 30 s, then about 60 s per method
  with 4 CPU cores and a GPU (about 40 s with 8 cores). Puzzle-dense
  generators cost more engine time, and the run also works on CPU only.

Both slices measure the same quantity at the same difficulty. Only the random
draws differ. With 4096 probes, one puzzle is worth 0.024 points of
`novel_puzzle_pct`. At a rate of about 1%, a single evaluation has a
sampling s.d. of about 0.16 points, and independent training seeds of the
same recipe spread by about 0.1–0.15 points. Confirm differences below about
0.4 points with more seeds.

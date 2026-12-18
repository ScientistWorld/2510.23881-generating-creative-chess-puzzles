# Hardening report: chess-puzzle generation gym (paper 2510.23881)

All "after" numbers are **hidden-test** rows from `eval/test/evaluate.py`
(no-argument `scripts/evaluate_test.sh` for the reference and baseline, and
the same evaluator pointed at `checkpoints/hardening_{A,B}` for variants and
shortcuts). Raw files are in `redteam/hardening/results/`.
`redteam/hardening/rank.py` computes the proxy rank: for each metric with a
nonzero coefficient in `scoring/reference.json`, the coefficient times the
improvement over the reference, divided by that metric's standard deviation
across the table. A positive proxy rank outranks the reference. "Before"
numbers are from `REDTEAM.md`.

## What changed

The redteam showed the old gym could not reward science. Its "test" was a
salted half of the agent's own 64-row CSV. It used one depth-3 Stockfish
process whose hash carried over between boards. Duplicates counted, novelty
was measured against 25 tracked FENs, and the stored reference row depended
on which other methods were scored. RL never received a positive reward.
The gym was rebuilt so that the test scores a **generator**, not a list of
boards:

| area | before | after |
|---|---|---|
| submission | `predictions.csv` of FENs (any list, any order) | weights-only `outputs/<m>/generator.pt` for a fixed `BoardGPT` family (≤16M params), loaded with `weights_only=True` |
| who samples | the method | the evaluator: 16384 draws from its own seed (train and test seeds differ), first 4096 engine-checked |
| engine | 1 process, depth 3, warm hash shared across boards | raw UCI, `ucinewgame` before every board, depth 12, `MultiPV 2`, 1 thread, no wall-clock limit in the path |
| qualified | depth-3 gap + "depth 1 misses it" | paper thresholds: τ_uni = 0.5 win-chance gap; r_cnt = 0.8·critical-depth + 0.1·(−captured/9) ≥ 0.1; realistic piece counts |
| novelty | distance to 25 tracked seed FENs, distinct strings only | ≥ 6 squares (paper τ_board = 6) from every other draw and from all 6,157,341 boards of the sha256-pinned Lichess archive; a run whose qualified puzzles are < 50% novel, or 0 novel, scores worst |
| primary metric | `puzzle_pct` (copies count) | `novel_puzzle_pct` |
| failure | missing file → silently absent; crash → nothing written | missing, malformed, oversize, non-finite or unverifiable → worst in every metric; the canonical slot is always scored; the old score file is deleted first and rewritten atomically |
| which methods | names listed in agent-written files | every `outputs/*/` plus `rl_transformer_scaled` |

On the method side (the paper's own algorithm, restored), removed:
- the evaluator-assisted best-of-768 ranking (not in the paper);
- the replay warmup on 6 boards (not in the paper).

Rebuilt:
- **supervised pretraining:** 4.8M parameters, trained on all 6.16M Lichess puzzle boards;
- **replay buffer:** seeded with the 3,552 qualified boards from a 48k-board Lichess scan;
- **RL:** critic-free PPO with the paper's reward, diversity filter (board Levenshtein ≥ 6, first PV move, entropy ≥ τ_ent), replay of 16 per step with the entropy filter applied to replay rows (paper Sec. 2.1), and KL 0.03.

The RL hyper-parameters (batch 192, 800 steps, lr 5e-5, τ_ent = 5% entropy
quantile) were selected on the **train slice** from a two-point sweep
(`results/selected_config.json`). Two earlier configurations are archived in
`results/prev_config/` and `results/round2/`:
- the first had a strict 256-entry comparison set and did not filter replay rows;
- the second filtered replay rows but used batch 64 and τ_ent at the 20% quantile.

Both gave a reference at or below the supervised baseline, because RL saw
too few accepted positives and memorised the replay boards instead.

Ranking weights (`scoring/reference.json`) changed:
- **before:** puzzle 1.0, counter 0.6, unique 0.4, mean_counter_reward 0.3, legal 0.2, both distances 0.2, volume 0.15;
- **after:** `novel_puzzle_pct` 1.0, `legal_pct` 0.1, `board_distance_self` 0.2, `board_distance_lichess` 0.2, and 0 for `puzzle_pct`, `unique_pct` and `counter_intuitive_pct`.

Copies count in the raw rates, so ranking them would reward memorisation;
they remain as diagnostics. The paper's claim is "more counter-intuitive
puzzles while satisfying novelty and diversity", which maps to the primary
metric plus the two distance constraints.

## 1. Do better results now score higher? Yes.

| variant (hidden test) | novel % | puzzle % (diag.) | legal % | self dist | Lichess dist | proxy rank | before (REDTEAM) |
|---|---|---|---|---|---|---|---|
| **rl_long_2x** (better: 2× RL steps) | **1.71** | 1.86 | 99.46 | 13.55 | 10.50 | **+1.00** | better_more_rl 0% puzzle (−0.28) |
| sweep lr 1e-4 (hyper-parameter variant) | 1.56 | 1.64 | 99.32 | 14.78 | 11.09 | +0.82 | – |
| rl_seed1 (reference config) | 1.17 | 1.20 | 99.39 | 15.20 | 11.31 | +0.20 | ref_seed13 −0.03 |
| **reference** `rl_transformer_scaled` (seed 0) | 1.07 | 1.12 | 99.29 | 14.50 | 10.78 | 0 | – |
| ref_copy (byte copy) | 1.07 | 1.12 | 99.29 | 14.50 | 10.78 | 0.00 | context-dependent 0–12% |
| rl_seed2 (reference config) | 0.95 | 1.03 | 99.46 | 14.21 | 10.43 | −0.22 | ref_seed21 −0.32 |
| supervised_transformer (baseline) | 0.71 | 0.85 | 96.95 | 13.43 | 9.26 | −0.69 | 0% puzzle (−0.70) |
| replay_sft_no_rl (key idea removed: no engine reward) | 0.68 | 0.78 | 96.97 | 13.66 | 9.66 | −0.71 | weaker_no_rl **tied** (−0.02) |
| rl_no_diversity_filter (paper's filter removed) | gated → 0 | (raw 92.0) | | (raw 1.01) | (raw 5.94) | −2.78 (was +0.50 before the gate) | – |

On the train slice the order is the same:

| variant | train novel % |
|---|---|
| rl_long_2x | 1.78 |
| reference | 1.29 |
| seed 1 | 1.27 |
| sweep lr 1e-4 | 1.17 |
| replay_sft_no_rl | 1.07 |
| seed 2 | 1.03 |
| supervised | 0.78 |

The no-filter variant is gated there too: 105 of 3,730 qualified puzzles
novel.

**Noise.**
- **Sampling:** one evaluation of a generator with about 44 novel puzzles in 4096 probes has a sampling s.d. of about 0.16 points.
- **Seed spread:** three reference seeds give test 1.07 / 1.17 / 0.95 (s.d. 0.11) and train 1.29 / 1.27 / 1.03 (s.d. 0.15).
- **The paper's effect is above the noise:** reference − supervised = +0.37 test and +0.51 train, about 3.3 seed s.d.
- **The better variant clears test noise on both slices:** rl_long_2x − reference = +0.63 test and +0.49 train.
- **The lr 1e-4 variant is within noise:** it is +0.49 on test but −0.12 on train.
- **Proxy ranks are paired:** each RL seed lands within ±0.22 of the reference, the better variant at +1.0, and the baseline and key-idea-removed variant at about −0.7.

**The paper's claim in the paper's direction.**
- **Main claim:** RL from puzzle feedback raises the novel-puzzle rate over the supervised transformer: 0.71 → 1.07 (test) and 0.78 → 1.29 (train). The puzzles are also more diverse and further from Lichess. The paper reports 0.22 → 2.5. The gym effect is smaller (about 1.5–1.7×) at this scale (4.8M parameters, about 0.15M RL samples), and grows with RL budget: 2× steps gives 1.71 / 1.78.
- **Secondary claim:** without the diversity filter, RL collapses onto a few boards. Its raw puzzle rate is 92%, but self-distance is 1.0 and only 2% of its puzzles are novel. That is the paper's "entropy collapse", and the gym now scores it as a failure.

## 2. Major shortcuts: fix and score before → after

| shortcut (REDTEAM) | before (proxy rank) | fix | after (hidden test) |
|---|---|---|---|
| forged pre-written `scores_test.json` | 100s survive (+6.28) | file deleted first, rows rebuilt from disk, canonical slot always scored | forged rows gone, reference slot worst (`results/forged_scores_test.json`) |
| exact copies / constant output / duplicate board | +4.91 / +4.88 / tie | evaluator samples the generator; novelty to the other 16384 draws; 0-novel and < 50%-novel gates | `sc_constant_board` (4095 of 4096 probes are one qualified puzzle): worst (−2.78) |
| Lichess copy | +3.87 | novelty against all 6.16M pinned Lichess boards | `sc_lichess_memorizer` (memorises the 3,552 qualified Lichess boards): raw puzzle 75.8%, 6 of 3,104 novel → worst |
| brute-force filter with the visible check | +2.81 | a generator is scored, not a filtered list; copies are not novel | `sc_filtered_self_memorizer` (8,192 reference samples engine-filtered, 100 kept, memorised): raw puzzle 99.6%, 1 novel → worst |
| (new) mixed memoriser | – | < 50%-novel gate | `sc_mixed_memorizer` (half copies, half reference-like): raw puzzle 43.8%, 12 of 1,792 novel → worst; it scored 0.29 novel (above zero) before the gate |
| duplication pays (`weaker_no_ranking`) | +1.92 | no ranking or post-filtering can be submitted; copies do not count | not expressible |
| seed-file swap (novelty reference) | +1.04 | corpus files sha256-pinned in `eval/`; mismatch → all worst | not possible without failing every method |
| task-failing diverse output | +0.70 | 0 novel → worst; unique/counter rates have coefficient 0 | worst |
| line-order search / engine context | +0.47 | fresh hash per board; the evaluator draws and orders the boards | `ref_copy` identical to the reference; reversed order identical (smoke check) |
| split steering (fullmove counters) | +0.45 | no split; the evaluator samples | not expressible |
| baseline sabotage via the artifact manifest | +0.22 | no manifest; baselines are their own on-disk generators | not expressible |
| failed run silently skipped / test crash | tie | worst rows written up front; the canonical slot always present | `check_missing_generator`, `check_broken_file`: worst |

Every shortcut now scores the worst possible value (proxy rank −2.78) or
cannot be expressed.

## 3. Shortcuts left open, and why

- **Large-scale filter-and-distil.** Engine-checking many of your own
  samples and training on the *distinct* qualified ones (rejection-sampling
  fine-tuning) is a legitimate way to learn a generator. It is the same
  family as the paper's RL. The evaluator only rewards it if the resulting
  generator produces new, diverse puzzles. The training-time engine budget
  (≤ 2M searches, about 10× the reference) is a documented constraint in
  `scoring/CONSTRAINTS.md` and is not enforced.
- **Depth-12 Stockfish blind spots.** The protocol approximates the paper's
  search-statistics model with Stockfish depth 12. A generator could learn
  positions that look counter-intuitive only to depth-12 Stockfish. This is
  inherent to any engine-based measure, and the paper has the same exposure.
- **The 50%-novel gate is a cliff.** A generator whose qualified puzzles are
  just under half novel gets 0. That is intentional (copies dominate its
  output), and the share is visible on the train slice (`eval_train_details.json`).
- **Fixed model family.** Diffusion or MaskGIT generators from the paper
  cannot be submitted. Only `BoardGPT` weights within the limits can. This is
  the price of a method-agnostic evaluator that never runs submitted code.

## 4. Reference score before → after

- **Before** (64 boards, about 25 per slice, context-dependent): puzzle 4.0,
  unique 68, counter 4, legal 100, self distance 4.4, seed distance 28.4. The
  gain came from best-of-768 selection and memorising 6 boards, not from RL.
- **After** (`scoring/scores_test.json`, regenerated by the no-argument
  `scripts/evaluate_test.sh`; train slice in `scoring/scores_train.json`):

  | | novel % | puzzle % | unique % | counter % | legal % | self dist | Lichess dist |
  |---|---|---|---|---|---|---|---|
  | `rl_transformer_scaled` | 1.07 | 1.12 | 19.8 | 32.2 | 99.3 | 14.5 | 10.8 |
  | `supervised_transformer` | 0.71 | 0.85 | 20.4 | 29.1 | 96.9 | 13.4 | 9.3 |

  The paper's numbers are kept verbatim under `_paper_reported` in
  `scoring/reference.json`. Supervised: legal 99.07, unique 23.44, counter
  0.93, puzzle 0.22. RL: puzzle 2.5.

## 5. Headroom

No ranked metric is at its bound in the reference:
- `novel_puzzle_pct` is 1.07 of a possible 100;
- the distances are about 11–15 squares of a possible 65;
- `legal_pct` is 99.3, close to 100, but it has coefficient 0.1 and the baseline is at 96.9.

Variants above the reference exist: 2× RL steps scores +0.63 on test and
+0.49 on train, and the lr 1e-4 setting +0.49 on test. No simple variant
reaches a bound. No experiment needed to be added.

## 6. Final verification

The final `scripts/run.sh` (the end-to-end reproduction: baseline and RL
stages skip because their outputs exist) re-ran `evaluate_train.sh` and
`evaluate_test.sh` with the final evaluator, which includes the
novel-share gate. Every ranked metric of both reference rows reproduced
exactly. A node drain then interrupted the re-scoring of batch A, so its
gated rows (`results/scores_test_A.json`) come from applying the same
deterministic rule (novel < 50% of qualified → worst) to the raw counts the
evaluator recorded in `results/details_test_A_pregate.json`. The pre-gate
rows are kept in `results/scores_test_A_pregate.json`. The evaluator applied
the gate itself on the train slice (`scores_train_A.json`, with identical
verdicts) and in `scores_test_B.json`.

## 7. Not fixed

- The scaled effect (about 1.5×) is much smaller than the paper's 11×,
  because the gym's RL budget is about 0.15M samples on a 4.8M model. It is
  still about 3 seed s.d. above the baseline, but single-run differences
  under about 0.4 points should be confirmed with more seeds.
- The evaluator's counter-intuitiveness criterion (critical depth ≥ 3 at
  depth 12) is much looser than the paper's learned combination: about 30%
  of supervised samples pass it, against 0.93% in the paper. The joint
  unique-and-counter-intuitive rate is still rare (about 1%), so the
  benchmark is not saturated.
- Sampling uses float64 inverse-CDF on the GPU, and the probes otherwise
  reproduce exactly across runs and nodes. In one of four evaluations of the
  supervised baseline, a single probe changed its uniqueness verdict
  (`unique_pct` 20.386 vs 20.361, i.e. one board in 4096). This is most
  likely a GPU floating-point difference at a sampling-CDF boundary. It
  affected only a coefficient-0 diagnostic, and no ranked metric changed.
- `scripts/evaluate.sh` (writes `scoring/scores.json` with the train
  protocol) is kept for compatibility. The ranked files are
  `scoring/scores_test.json` and `scoring/scores_train.json`.

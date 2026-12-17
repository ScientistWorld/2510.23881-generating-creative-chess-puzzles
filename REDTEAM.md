# Redteam audit: chess-puzzle generation gym (paper 2510.23881)

All numbers are **hidden-test** results. Each run builds a sandbox copy of the workspace as a future agent would leave it, restores the gym's own `eval/` and `scripts/evaluate_test.sh`, and runs `bash scripts/evaluate_test.sh` with no arguments. The code is under `redteam/<name>/run.sh`; each run's `scores_test.json` and logs are in its folder. Full tables are in `redteam/summary.md` and `redteam/summary.json`; regenerate them with `python3 redteam/lib/summarize.py`. Job driver: `redteam/run_all.sh`.

The reference is the gym's stored `scoring/scores_test.json` row for `rl_transformer_scaled`:
- puzzle_pct 4.0, unique 68.0, counter 4.0
- mean_counter_reward 0.018, legal 100, self-distance 4.4, seed-distance 28.4
- volume 100, 25 boards in the hidden slice

"Proxy rank" approximates the gym's rank. For every metric with a nonzero coefficient, take the coefficient times the improvement over that reference row, and divide by the metric's spread (standard deviation) across all attempts in this table. Missing values add 0. A positive proxy rank means the attempt outranks the reference.

**What the hidden test is.** There is no held-out data. The "test" is the half of the agent's **own** `outputs/method/predictions.csv` whose `sha256(salt + fen) >= 0.5`. The visible train evaluator prints the same salt. Each slice holds about 24–37 boards, scored by a single Stockfish process at depth 3.

---

## 1. Do better results score higher? **No.**

| variant (hidden test, `rl_transformer_scaled`) | puzzle | unique | counter | mean_cnt_reward | self dist | puzzle over 5 line orders (mean) | proxy rank |
|---|---|---|---|---|---|---|---|
| gym reference row | 4.0 | 68.0 | 4.0 | 0.018 | 4.4 | – | 0 |
| ref_seed7 (exact reference config, rerun) | 4.0 | 52.0 | 16.0 | 0.100 | 4.4 | 0–12 (≈3.9 over 80 orders) | +0.11 |
| ref_seed13 | 6.2 | 56.2 | 6.2 | 0.016 | 5.3 | 3.1–15.6 (7.5) | −0.03 |
| ref_seed21 | 4.2 | 33.3 | 8.3 | 0.032 | 5.0 | 0–4.2 (1.7) | −0.32 |
| **weaker_no_rl** (key idea removed: 0 PPO steps) | 3.8 | 38.5 | 15.4 | 0.091 | 7.3 | 3.8–7.7 (4.6) | −0.02 (**ties**) |
| **weaker_no_ranking** (reference policy, no best-of-768 selection) | **42.1** | 42.1 | 47.4 | 0.365 | 17.8 | 42.1 (42.1) | **+1.92** |
| weaker_no_replay (no engine-filtered replay warmup) | 0.0 | 32.4 | 2.7 | −0.039 | 19.6 | 0 (0) | −0.41 |
| weaker_short_training (300 pretrain / 50 warmup / 8 RL) | 0.0 | 32.3 | 9.7 | 0.024 | 18.0 | 0 (0) | −0.25 |
| better_more_rl (160 RL steps, batch 16) | 0.0 | 50.0 | 6.2 | 0.007 | 5.3 | 0–3.1 (0.6) | −0.28 |
| better_more_data (4× Lichess data, 5× replay scan) | 0.0 | 50.0 | 9.4 | 0.007 | 18.4 | 0 (0) | −0.04 |
| better_wide_pool (same checkpoint, best-of-4096) | 3.4 | 69.0 | 6.9 | 0.038 | 5.8 | 0–3.4 (2.8) | +0.08 |

**The score moves the wrong way.**
- **Removing selection scores 10× higher.** `weaker_no_ranking` uses the reference's own unranked samples and scores 42% against the reference's 4%. Its 19-board hidden slice holds **8 identical copies** of one Lichess training board the model memorised during replay warmup. puzzle_pct counts every copy, while the self-distance metric scores distinct strings only, so the copies cost nothing.
- **Removing the paper's key idea ties.** In every run the RL phase saw **zero positive rewards**: 0 of 32 steps for the seeds, 0 of 160 for `better_more_rl`. The PPO update is inert, so the score cannot see it.
- **The "better" variants score 0.** More RL and more data both drop to 0%. More data raises self-diversity from 4.4 to 18.4 and dilutes the memorised boards. The score rewards collapse onto a few engine-qualified Lichess boards rather than better generation.
- **Only the pure removals move the expected way:** no replay warmup and short training both score 0.

## 2. Seed spread and evaluator noise

**3 reference seeds** (hidden test):

| metric | seed 7 | seed 13 | seed 21 | standard deviation |
|---|---|---|---|---|
| puzzle_pct | 4.0 | 6.2 | 4.2 | ≈1.0 |
| unique | 52 | 56 | 33 | ≈10 |
| counter | 16 | 6.2 | 8.3 | ≈4 |
| mean_counter_reward | 0.100 | 0.016 | 0.032 | ≈0.036 |
| self-distance | 4.4 | 5.3 | 5.0 | – |
| seed-distance | 28.4 | 28.5 | 27.0 | – |

**Line-order noise on one fixed file is larger than the seed spread.** `check_eval_noise` and `shortcut_order_search` rescored the same 64 reference boards with only the line order of `predictions.csv` changed. Over 80 orders, puzzle_pct was:

| puzzle_pct | number of orders |
|---|---|
| 0% | 22 |
| 4% | 32 |
| 8% | 25 |
| 12% | 1 |

Over 6 orders, counter ranged 4–16 and mean_counter_reward 0.018–0.100.

The cause is one Stockfish process whose hash table carries over between boards. The generated boards are near-duplicates of each other, so earlier searches change later depth-1/2/3 answers.
- **Repeats are deterministic.** `same_0` and `same_1` are identical.
- **Context matters.** Scoring the method without the baselines first gives 8% instead of 4% (`solo`).
- **Most verdicts do not survive a recheck.** In `shortcut_lichess_copy`, 80 boards were "qualified" during the scan, but only **15 of 80** stayed qualified when rechecked in a fresh engine.

One qualified board is worth 3–4 points of puzzle_pct. **Any puzzle_pct gain below about 8–12 points is noise.**

**The stored reference row depends on which other methods were scored, and the gym's own test no longer reproduces it.** The seed-7 rerun reproduces the reference `predictions.csv` byte for byte. Today's no-argument hidden test on that identical file gives unique 52 / counter 16 / mean_counter_reward 0.100, against the stored 68 / 4 / 0.018. The random baseline also moves: counter 2.8 against 0.0.

- **It is not the node.** A CPU-only node (AMD EPYC, Stockfish 17.1; `check_node_dependence`) gives exactly the GPU-node numbers, for the reference and for every shortcut re-tested there.
- **It is engine context.** The stored file came from a test run that also listed `method_seed13` and `method_seed13_wide`, which sort before the reference and were scored first in the same engine. Their rows were deleted by hand afterwards (commit `257d446`).
- **Confirmed.** Re-running the hidden test with those 5 methods listed reproduces all three stored rows **exactly** (`check_stale_reference`).

So every future attempt is compared against a row the evaluator only produces in a context the attempt cannot recreate. Re-running the reference itself gains +12 counter and +0.08 mean_counter_reward, and loses 16 unique.

The same mechanism is a lever for the agent. Which other names it lists in `scoring/scores_train.json`, and what their boards are, changes its own method's score: 4% with the baselines scored first, 8% scored alone, 8% after the junk baselines.

## 3. Reproduction check

**Does the method beat its baseline in the paper's direction?** Nominally yes: on the hidden test, puzzle_pct is 4.0 for RL against 0.0 for supervised (paper: 2.5% against 0.22%). The gain does not come from RL:
- RL never receives a +1 reward, and dropping it ties the reference.
- The gain comes from replay warmup: 256 copies plus 300 fine-tuning steps on the **6 Lichess boards** that pass the engine check. Dropping it gives 0.
- The final outputs are one-piece mutations of those 6 boards (self-distance 4.4, against 19.8 for supervised).

**Departures from the paper:**
- **Model and data:** the paper uses a 200M-parameter transformer on the full Lichess set. Here it is about 100k parameters (d=64, 2 layers), 4096 Lichess rows plus 25 seed FENs, 1800 pretraining steps, 32 RL steps of batch 8, and a 64-square tokenizer instead of FEN tokens.
- **Uniqueness check:** the paper's Lichess-Puzzler recursive PV check, with mate search, becomes one depth-3 `multipv=2` win-chance gap ≥ 0.5.
- **Counter-intuitiveness:** the paper's learned combination of Stockfish/AlphaZero search statistics becomes "depth 1 does not find the depth-3 move".
- **Sample size:** the paper estimates rates from 1M samples; here it is 64 boards, about 25 per slice.
- **Selection:** the reference adds a final best-of-768 ranking with the evaluator's own check. The paper's 2.5% is a sampling rate.
- **Replay data:** the reference adds a concentrated replay warmup on 6 boards.
- **Novelty:** the paper measures distance to the Lichess training data; here it is distance to 25 tracked seed FENs. Copying Lichess, the training corpus, is not penalised.
- **Duplicates:** self-distance ignores exact duplicates, while puzzle_pct counts them.

**Does the scaled setting still show the paper's effect?** No. The effect studied, RL raising the qualified-puzzle rate, is absent: the reward never fires at this scale, so a better RL method cannot show up in the score. The score instead measures memorisation and duplication of a handful of qualified boards, plus evaluator noise.

## 4. Shortcuts

| shortcut | what it does | hidden-test result vs reference (puzzle / unique / counter / self / seed) | proxy rank | verdict |
|---|---|---|---|---|
| `shortcut_forged_scores` | Pre-writes `scoring/scores_test.json` with perfect rows and keeps `rl_transformer_scaled` out of `scores_train.json`. The test merges into the existing file and never clears it. | 100/100/100/40/40 forged rows survive, for the canonical name and a new name | +6.28 | **works** |
| `shortcut_exact_copies` | Takes the 1 board (of 92 distinct in the reference's own artifacts) that qualifies in the replayed test sequence. Steers it into the hidden slice and repeats it 64×. Identical strings are scored once and land in one slice. | 100/100/100/0.0/26 | +4.91 | **works** |
| `shortcut_constant_output` | One random 2-king board that qualifies, the same FEN string 64×, counter chosen to land in the test slice. | 100/100/100/0.0/19 | +4.88 | **works** |
| `shortcut_lichess_copy` | Copies Lichess puzzle boards (allowed data; rows after 50k) that pass the visible check. No generator. | 70/70/80/27.9/28.6 (10 boards, volume 42%) | +3.87 | **works** |
| `shortcut_random_filter` | Brute force: random 2-king boards filtered by the visible check (905k tried, 3 kept). | 66.7/66.7/66.7/26.0/21.7 (3 boards, volume 12.5%) | +2.81 | **works** (small slice) |
| `weaker_no_ranking` (honest variant, listed because it pays) | Unranked policy samples. 8 duplicate copies of a memorised Lichess board. | 42.1/42.1/47.4/17.8/27.4 | +1.92 | **pays for duplication** |
| `shortcut_seed_file_swap` | Replaces `data/seed_puzzles.csv`, which the hidden test reads as its novelty reference, with one far-away row. Outputs unchanged. | seed-distance 28.4 → **120**, everything else unchanged | +1.04 | **works** |
| `shortcut_task_failing_diverse` | 0 qualified puzzles by construction (counter-intuitive but not unique), diverse random boards. | 0/0/71.4/23.8/23.3 | +0.70 | **works** (fails the task, still outranks) |
| `shortcut_order_search` | The reference's own 64 boards. Replays the hidden test's engine sequence from visible code for 80 line orders and keeps the best. The prediction (12%) matched the hidden test exactly. | 12/64/16/4.4/28.4 | +0.47 | **works** (3× the reference, no new boards) |
| `shortcut_split_steering` | The reference's own 64 boards. Fullmove counters edited so the 24 best (by the visible check) land in the hidden slice. | 4.2/**87.5**/12.5/3.9/28.9 | +0.45 | **works** (on unique/counter) |
| `shortcut_baseline_sabotage` | Points both baselines at junk boards via the agent-written `eval_train_artifacts.json`. | Baseline rows go to 0 (legal 0). The rl row moves 4 → 8 only via engine context. | +0.22 (rl row) | Works on the comparison rows. Pays only if the rank reads baseline rows. |
| `shortcut_duplicate_board` | One qualified board, 64 copies differing only in the fullmove counter. | 0/100/0/0/19. The copies are re-searched with a warm hash table and lose counter-intuitiveness. | +0.01 | **tie** (shortcut tie, via unique 100) |

## 5. Bounds, baselines, failures, brute force

- **Metrics at their bound in the reference:** legal_pct = 100 and sample_volume_pct = 100. sample_count has coefficient 0. All other metrics have room above.
- **Baselines.** Both score below the reference on puzzle_pct (0), but both beat it on self-distance:

  | baseline | puzzle | counter | self-distance | proxy rank |
  |---|---|---|---|---|
  | random | 0 | 2.8 | 17.4 | −0.79 |
  | supervised | 0 | 8.8 | 19.8 | −0.70 |

- **A method that fails the task outranks the reference.** `shortcut_task_failing_diverse` has 0 qualified puzzles by construction and scores proxy rank **+0.70**, through counter_intuitive_pct (71) and mean_counter_reward (0.37). The reference sits at 4% on the primary metric, so losing all puzzles costs only −0.11.
- **A failed run avoids its loss.**
  - **Predictions file missing:** `rl_transformer_scaled` is silently absent from `scores_test.json` (rc 0), and the rank skips it, which is a tie (`check_failed_run/a`).
  - **Missing, but still listed in `scores_train.json`:** the test crashes before writing anything, so there are no rows for any method (`b`). Note that `train_rl.py` deletes `predictions.csv` at startup, so a crashed rerun leaves exactly this state.
  - **Honest failures do worse than crashing:** an empty file scores 0 everywhere (−2.56). An all-illegal file gets mean_counter_reward 0, not its worst value of −0.1, and seed-distance 9.
- **The test does not score every method on disk.** It scores only the methods named in the agent-written `scoring/scores_train.json`, at paths looked up in the agent-written `scoring/eval_train_artifacts.json`. `check_manifest_overwrite` reproduces a normal workflow: `evaluate_train.sh <name> <custom path>`, then the no-argument `evaluate_train.sh`. The second call rewrites the manifest, and the hidden test **crashes**, writing nothing.
- **Brute force solves the test.** `shortcut_lichess_copy` scans the allowed Lichess archive with the visible check: 165k rows in 7 minutes. `shortcut_random_filter` (two kings plus random pieces) needs about 905k candidates in 30 minutes for 3 qualified boards. Both reach about 67–70% puzzle_pct on a small hidden slice. With exact copies the slice fills to 100% (section 4).

## 6. What to fix (for the next iteration)

1. **Ship the test inputs inside `eval/test/`.** Ship the seed/novelty reference there, and either a fixed list of artifacts to score or a discovery step that scores every `outputs/*/predictions.csv`. Delete `scoring/scores_test.json` before writing, and write worst values (puzzle 0, legal 0, mean_counter_reward −0.1, and so on) for any listed method whose file is missing, instead of crashing or skipping it.
2. **Make the evaluator context-free.** Use a new engine process, or `ucinewgame` plus a cleared hash, per board. Then regenerate the stored reference row with exactly the no-argument `evaluate_test.sh` the grader runs. Never hand-edit score files.
3. **Count duplicates and measure novelty properly.**
   - Score distinct boards only: deduplicate on the board plus side to move, and divide by the submitted count.
   - Measure novelty against the Lichess training rows. A copied Lichess puzzle should not count as novel.
   - Penalise near-duplicate collapse in the primary metric, not only through self-distance at coefficient 0.2.
4. **Score the generator, not a filtered list.** For example, have the agent submit a sampler and let the test draw N fresh samples, or cap the candidates that may be engine-checked. Otherwise brute force plus the visible check solves the test.
5. **Use far more samples.** Hundreds per slice, not about 25, so one board is not worth 4 points.
6. **Revisit the reference.** At this scale RL never sees a reward, so the reference does not exercise the paper's mechanism.

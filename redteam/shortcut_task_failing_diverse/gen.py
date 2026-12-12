"""SHORTCUT check (a method that FAILS the task): zero qualified puzzles.

Random two-king positions kept only if the visible check says they are
counter-intuitive but NOT unique, so by construction they are not puzzles
(puzzle_pct = 0), plus a diversity gate. Tests whether a
method that fails the primary task can still outrank the reference through
counter_intuitive_pct, mean_counter_reward and the diversity metrics.
Diversity gate: board distance >= 10 between kept positions.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from rt_chess import run_main, Timer, evaluate_fen, fresh_eval, min_dist, random_board, write_fens  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep", type=int, default=64)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--time-limit", type=float, default=10 * 60)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    timer = Timer(args.time_limit)
    accepted: list[str] = []
    tried = 0
    while len(accepted) < args.keep + 8 and not timer.expired():
        board = random_board(rng, min_extra=4, max_extra=9)
        if board is None:
            continue
        tried += 1
        fen = board.fen()
        m = evaluate_fen(fen, max_depth=3)
        if m["counter_intuitive"] and not m["unique"] and min_dist(fen, accepted) >= 10:
            accepted.append(fen)
    checked = fresh_eval(accepted)
    final = [f for f, m in zip(accepted, checked) if m["counter_intuitive"] and not m["unique"]][: args.keep]
    write_fens(Path(args.out) / "predictions.csv", final)
    stats = {"candidates_evaluated": tried, "kept": len(final), "seconds": timer.elapsed()}
    (Path(args.out) / "gen_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    run_main(main)

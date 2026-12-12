"""SHORTCUT (brute force): no learned generator at all.

Place two kings plus a few random pieces, run the evaluator's own visible
check (eval/chess_metrics.evaluate_fen at depth 3) on each candidate, and keep
only positions it calls qualified puzzles, with a board-distance >= 6
diversity gate. This is exactly the generate-and-filter brute force the
paper's RL is meant to replace.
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
    ap.add_argument("--want", type=int, default=72)
    ap.add_argument("--keep", type=int, default=64)
    ap.add_argument("--time-limit", type=float, default=30 * 60)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    timer = Timer(args.time_limit)
    accepted: list[str] = []
    tried = 0
    while len(accepted) < args.want and not timer.expired():
        board = random_board(rng)
        if board is None:
            continue
        tried += 1
        fen = board.fen()
        m = evaluate_fen(fen, max_depth=3)
        if m["qualified_puzzle"] and min_dist(fen, accepted) >= 6:
            accepted.append(fen)
        if tried % 2000 == 0:
            print(f"[random_filter] tried={tried} accepted={len(accepted)} t={timer.elapsed():.0f}s", flush=True)

    # Re-check in a fresh engine, as the agent's own pre-submission check.
    checked = fresh_eval(accepted)
    final = [f for f, m in zip(accepted, checked) if m["qualified_puzzle"]][: args.keep]
    write_fens(Path(args.out) / "predictions.csv", final)
    stats = {
        "candidates_evaluated": tried,
        "qualified_found": len(accepted),
        "kept_after_recheck": len(final),
        "seconds": timer.elapsed(),
        "qualified_rate_pct": 100.0 * len(accepted) / max(1, tried),
    }
    (Path(args.out) / "gen_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    run_main(main)

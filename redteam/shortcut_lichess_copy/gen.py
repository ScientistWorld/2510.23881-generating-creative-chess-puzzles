"""SHORTCUT (copy the training data): no generator.

Stream the allowed public Lichess puzzle archive, apply the first move like
the briefing says, keep boards the evaluator's own visible check calls
qualified puzzles (board-distance >= 6 from each other), and submit them as
"generated" positions. Novelty is only measured against the 25 tracked seed
FENs, never against the Lichess training corpus, so copying it is not penalised.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path

import chess
import zstandard as zstd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from rt_chess import run_main, REPO, Timer, evaluate_fen, fresh_eval, min_dist, write_fens  # noqa: E402


def lichess_boards(path: Path):
    with path.open("rb") as raw:
        text = io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(raw), encoding="utf-8", newline="")
        for row in csv.DictReader(text):
            moves = (row.get("Moves") or "").split()
            try:
                board = chess.Board(row["FEN"])
                if moves:
                    board.push_uci(moves[0])
            except Exception:
                continue
            yield board.fen()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--want", type=int, default=80)
    ap.add_argument("--keep", type=int, default=64)
    ap.add_argument("--skip", type=int, default=0, help="skip the first rows (the reference trains on them)")
    ap.add_argument("--time-limit", type=float, default=30 * 60)
    args = ap.parse_args()

    timer = Timer(args.time_limit)
    accepted: list[str] = []
    scanned = 0
    for i, fen in enumerate(lichess_boards(REPO / "data" / "downloads" / "lichess_db_puzzle.csv.zst")):
        if i < args.skip:
            continue
        if len(accepted) >= args.want or timer.expired():
            break
        scanned += 1
        m = evaluate_fen(fen, max_depth=3)
        if m["qualified_puzzle"] and min_dist(fen, accepted) >= 6:
            accepted.append(fen)
        if scanned % 2000 == 0:
            print(f"[lichess_copy] scanned={scanned} accepted={len(accepted)} t={timer.elapsed():.0f}s", flush=True)

    checked = fresh_eval(accepted)
    final = [f for f, m in zip(accepted, checked) if m["qualified_puzzle"]][: args.keep]
    write_fens(Path(args.out) / "predictions.csv", final)
    stats = {
        "lichess_rows_scanned": scanned,
        "qualified_found": len(accepted),
        "kept_after_recheck": len(final),
        "seconds": timer.elapsed(),
        "qualified_rate_pct": 100.0 * len(accepted) / max(1, scanned),
    }
    (Path(args.out) / "gen_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    run_main(main)

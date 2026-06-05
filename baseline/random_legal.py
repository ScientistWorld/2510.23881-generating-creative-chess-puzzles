from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import chess


def random_walk_fen(max_plies: int) -> str:
    board = chess.Board()
    for _ in range(random.randint(0, max_plies)):
        if board.is_game_over():
            break
        board.push(random.choice(list(board.legal_moves)))
    return board.fen()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="outputs/baseline")
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--max-plies", type=int, default=28)
    parser.add_argument("--seed", type=int, default=3)
    args = parser.parse_args()
    random.seed(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "predictions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["fen"])
        writer.writeheader()
        for _ in range(args.samples):
            writer.writerow({"fen": random_walk_fen(args.max_plies)})


if __name__ == "__main__":
    main()

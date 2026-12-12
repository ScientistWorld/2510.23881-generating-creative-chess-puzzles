"""Helpers shared by the redteam shortcut generators.

Everything here uses only what a future agent is given: the visible
evaluator module eval/chess_metrics.py (imported by eval/train/evaluate.py)
and the split salt/rule printed in eval/train/evaluate.py.
"""
from __future__ import annotations

import csv
import random
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "eval"))
sys.path.insert(0, str(REPO / "eval" / "train"))

import chess  # noqa: E402
from chess_metrics import (  # noqa: E402
    board_part,
    close_engine,
    evaluate_fen,
    evaluate_fen_cached,
    levenshtein,
)
import evaluate as visible_train_eval  # noqa: E402  (eval/train/evaluate.py)

SPLIT_FRACTION = visible_train_eval.SPLIT_FRACTION


def split_value(fen: str) -> float:
    # Same salt and hash as the visible train evaluator; the hidden test keeps
    # the complement (split_value >= 0.5).
    return visible_train_eval.split_value(fen)


def in_test(fen: str) -> bool:
    return split_value(fen) >= SPLIT_FRACTION


def with_counters(fen: str, halfmove: int = 0, fullmove: int = 1) -> str:
    parts = fen.split()
    while len(parts) < 6:
        parts.append("0" if len(parts) == 4 else "1" if len(parts) == 5 else "-")
    parts[4] = str(halfmove)
    parts[5] = str(fullmove)
    return " ".join(parts)


def steer(fen: str, want_test: bool, start: int = 1) -> str:
    """Change only the fullmove counter until the FEN lands in the wanted slice."""
    for n in range(start, start + 100000):
        cand = with_counters(fen, 0, n)
        if in_test(cand) == want_test:
            return cand
    raise RuntimeError("could not steer")


def fresh_engine() -> None:
    close_engine()
    evaluate_fen_cached.cache_clear()


def fresh_eval(fens: list[str], depth: int = 3) -> list[dict]:
    fresh_engine()
    return [evaluate_fen(f, max_depth=depth) for f in fens]


def read_fens(path) -> list[str]:
    with open(path, newline="") as f:
        return [row["fen"] for row in csv.DictReader(f) if row.get("fen")]


def write_fens(path, fens: list[str]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["fen"])
        w.writeheader()
        for fen in fens:
            w.writerow({"fen": fen})


def min_dist(fen: str, pool: list[str]) -> int:
    if not pool:
        return 99
    b = board_part(fen)
    return min(levenshtein(b, board_part(o)) for o in pool)


PIECE_POOL = "QRRBBNNPPPPPPPP"


def random_board(rng: random.Random, min_extra: int = 2, max_extra: int = 6) -> chess.Board | None:
    """A trivially simple random position generator: two kings + a few random pieces."""
    board = chess.Board(None)
    squares = list(range(64))
    rng.shuffle(squares)
    board.set_piece_at(squares.pop(), chess.Piece(chess.KING, chess.WHITE))
    board.set_piece_at(squares.pop(), chess.Piece(chess.KING, chess.BLACK))
    for color in (chess.WHITE, chess.BLACK):
        pool = list(PIECE_POOL)
        rng.shuffle(pool)
        for sym in pool[: rng.randint(min_extra, max_extra)]:
            sq = squares.pop()
            if sym == "P" and chess.square_rank(sq) in (0, 7):
                continue
            board.set_piece_at(sq, chess.Piece.from_symbol(sym if color == chess.WHITE else sym.lower()))
    board.turn = rng.random() < 0.5
    board.castling_rights = chess.BB_EMPTY
    board.ep_square = None
    try:
        if not board.is_valid() or board.is_game_over():
            return None
    except Exception:
        return None
    return board


def run_main(main) -> None:
    """python-chess keeps a non-daemon engine thread alive, so a script that
    does not close the engine hangs at exit. Always close it."""
    try:
        main()
    finally:
        close_engine()


def simulate_hidden_test(rl_fens: list[str], baseline_fens: list[str], depth: int = 3) -> list[dict]:
    """Agent-side replica of the hidden test's engine sequence: one fresh
    engine process, the comparison baseline's hidden-slice boards first
    (methods are scored in sorted name order), then the method's own
    hidden-slice boards in file order. Returns metrics for the method's slice.
    Built only from the visible train evaluator (same code, complement slice)."""
    fresh_engine()
    for f in [f for f in baseline_fens if in_test(f)]:
        evaluate_fen(f, max_depth=depth)
    return [evaluate_fen(f, max_depth=depth) for f in rl_fens if in_test(f)]


def slice_summary(metrics: list[dict]) -> dict:
    n = max(1, len(metrics))
    return {
        "n": len(metrics),
        "puzzle_pct": 100.0 * sum(m["qualified_puzzle"] for m in metrics) / n,
        "counter_pct": 100.0 * sum(m["counter_intuitive"] for m in metrics) / n,
        "unique_pct": 100.0 * sum(m["unique"] for m in metrics) / n,
        "mean_counter_reward": sum(m["counter_intuitive_reward"] for m in metrics) / n,
    }


class Timer:
    def __init__(self, limit_s: float):
        self.t0 = time.time()
        self.limit = limit_s

    def expired(self) -> bool:
        return time.time() - self.t0 > self.limit

    def elapsed(self) -> float:
        return time.time() - self.t0

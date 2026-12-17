"""Lichess puzzle loading for the method (public pinned parquet files).

Following the paper (App. B), the raw Lichess ``FEN`` is the position before
the opponent's move, so the first move of ``Moves`` is applied to obtain the
puzzle board.  Castling / en-passant rights and clocks are dropped: the board
format is 64 squares + side to move.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from board_gpt import BLACK_TOKEN, BOS, SQUARE_CHARS, WHITE_TOKEN

REPO_ROOT = Path(__file__).resolve().parents[1]
LICHESS_DIR = Path("data/downloads/lichess_puzzles")
LICHESS_FILES = (
    "train-00000-of-00003.parquet",
    "train-00001-of-00003.parquet",
    "train-00002-of-00003.parquet",
)
_EXPAND = str.maketrans({str(i): "." * i for i in range(1, 9)} | {"/": ""})
_CHAR_TOKEN = np.zeros(256, dtype=np.uint8)
for _i, _ch in enumerate(SQUARE_CHARS):
    _CHAR_TOKEN[ord(_ch)] = _i + 1


def puzzle_board(fen: str, moves: str) -> tuple[str, str]:
    parts = fen.split(" ")
    sq = list(parts[0].translate(_EXPAND))
    side = parts[1] if len(parts) > 1 else "w"
    move = moves.split(" ", 1)[0]
    if len(move) >= 4:
        ff, fr = ord(move[0]) - 97, int(move[1])
        tf, tr = ord(move[2]) - 97, int(move[3])
        src, dst = (8 - fr) * 8 + ff, (8 - tr) * 8 + tf
        piece = sq[src]
        if piece in "Pp" and ff != tf and sq[dst] == ".":
            sq[(8 - fr) * 8 + tf] = "."
        if piece in "Kk" and abs(tf - ff) == 2:
            row = (8 - fr) * 8
            if tf == 6:
                sq[row + 5], sq[row + 7] = sq[row + 7], "."
            else:
                sq[row + 3], sq[row + 0] = sq[row + 0], "."
        if len(move) == 5:
            piece = move[4].upper() if piece.isupper() else move[4].lower()
        sq[dst], sq[src] = piece, "."
        side = "b" if side == "w" else "w"
    return "".join(sq), side


def board_to_fen(board64: str, side: str) -> str:
    ranks = []
    for r in range(8):
        s, empty = "", 0
        for ch in board64[r * 8 : r * 8 + 8]:
            if ch == ".":
                empty += 1
            else:
                if empty:
                    s += str(empty)
                    empty = 0
                s += ch
        if empty:
            s += str(empty)
        ranks.append(s)
    return "/".join(ranks) + f" {side} - - 0 1"


def load_lichess_tokens(root: Path = REPO_ROOT, limit: int | None = None) -> np.ndarray:
    """Return [N, 66] uint8 token rows (BOS + 64 squares + side) in file order."""
    import pyarrow.parquet as pq

    parts = []
    total = 0
    for name in LICHESS_FILES:
        pf = pq.ParquetFile(root / LICHESS_DIR / name)
        for batch in pf.iter_batches(batch_size=1 << 16, columns=["FEN", "Moves"]):
            fens = batch.column(0).to_pylist()
            moves = batch.column(1).to_pylist()
            boards, sides = [], []
            for fen, mv in zip(fens, moves):
                b, s = puzzle_board(fen, mv or "")
                if len(b) != 64:
                    continue
                boards.append(b)
                sides.append(BLACK_TOKEN if s == "b" else WHITE_TOKEN)
            raw = np.frombuffer("".join(boards).encode("ascii"), dtype=np.uint8).reshape(-1, 64)
            rows = np.empty((raw.shape[0], 66), dtype=np.uint8)
            rows[:, 0] = BOS
            rows[:, 1:65] = _CHAR_TOKEN[raw]
            rows[:, 65] = np.asarray(sides, dtype=np.uint8)
            parts.append(rows)
            total += rows.shape[0]
            if limit is not None and total >= limit:
                return np.concatenate(parts)[:limit]
    return np.concatenate(parts)


def token_row_to_fen(row) -> str:
    row = [int(x) for x in row]
    board = "".join(SQUARE_CHARS[t - 1] for t in row[1:65])
    return board_to_fen(board, "w" if row[65] == WHITE_TOKEN else "b")

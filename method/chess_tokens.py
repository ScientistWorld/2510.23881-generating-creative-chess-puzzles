"""Chess-specialized tokenization for FEN strings.

The paper uses a discrete FEN representation with a 31-token vocabulary.
This reproduction keeps that spirit with a compact character-level FEN
tokenizer and explicit BOS/EOS/PAD tokens.
"""

from __future__ import annotations

TOKENS = [
    "<pad>",
    "<bos>",
    "<eos>",
    " ",
    "/",
    "-",
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "K",
    "Q",
    "R",
    "B",
    "N",
    "P",
    "k",
    "q",
    "r",
    "b",
    "n",
    "p",
    "w",
    "a",
    "c",
    "d",
    "e",
    "f",
    "g",
    "h",
    ".",
]

TOKEN_TO_ID = {token: idx for idx, token in enumerate(TOKENS)}
ID_TO_TOKEN = {idx: token for token, idx in TOKEN_TO_ID.items()}
PAD_ID = TOKEN_TO_ID["<pad>"]
BOS_ID = TOKEN_TO_ID["<bos>"]
EOS_ID = TOKEN_TO_ID["<eos>"]
VOCAB_SIZE = len(TOKENS)
SQUARE_TOKENS = set("KQRBNPkqrbnp.")


def expand_board(board: str) -> str:
    squares: list[str] = []
    for char in board:
        if char == "/":
            continue
        if char.isdigit():
            squares.extend("." for _ in range(int(char)))
        elif char in SQUARE_TOKENS:
            squares.append(char)
    if len(squares) < 64:
        squares.extend("." for _ in range(64 - len(squares)))
    return "".join(squares[:64])


def compress_board(squares: str) -> str:
    ranks = []
    squares = (squares + "." * 64)[:64]
    for start in range(0, 64, 8):
        empties = 0
        rank = []
        for char in squares[start : start + 8]:
            if char == ".":
                empties += 1
            else:
                if empties:
                    rank.append(str(empties))
                    empties = 0
                rank.append(char)
        if empties:
            rank.append(str(empties))
        ranks.append("".join(rank) or "8")
    return "/".join(ranks)


def normalize_fen(fen: str) -> str:
    parts = fen.strip().split()
    if not parts:
        return "." * 64 + " w"
    if len(parts[0]) == 64 and all(char in SQUARE_TOKENS for char in parts[0]):
        turn = parts[1] if len(parts) > 1 and parts[1] in {"w", "b"} else "w"
        return f"{parts[0]} {turn}"
    board = expand_board(parts[0])
    turn = parts[1] if len(parts) > 1 and parts[1] in {"w", "b"} else "w"
    return f"{board} {turn}"


def encode(fen: str, max_len: int) -> list[int]:
    text = normalize_fen(fen)
    ids = [BOS_ID]
    for char in text:
        ids.append(TOKEN_TO_ID.get(char, TOKEN_TO_ID["-"]))
    ids.append(EOS_ID)
    if len(ids) > max_len:
        ids = ids[: max_len - 1] + [EOS_ID]
    return ids + [PAD_ID] * (max_len - len(ids))


def decode(ids: list[int]) -> str:
    chars: list[str] = []
    for idx in ids:
        if idx == EOS_ID:
            break
        if idx in (PAD_ID, BOS_ID):
            continue
        chars.append(ID_TO_TOKEN.get(int(idx), ""))
    text = normalize_fen("".join(chars))
    parts = text.split()
    board = compress_board(parts[0] if parts else "." * 64)
    turn = parts[1] if len(parts) > 1 and parts[1] in {"w", "b"} else "w"
    return f"{board} {turn} - - 0 1"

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
]

TOKEN_TO_ID = {token: idx for idx, token in enumerate(TOKENS)}
ID_TO_TOKEN = {idx: token for token, idx in TOKEN_TO_ID.items()}
PAD_ID = TOKEN_TO_ID["<pad>"]
BOS_ID = TOKEN_TO_ID["<bos>"]
EOS_ID = TOKEN_TO_ID["<eos>"]
VOCAB_SIZE = len(TOKENS)


def normalize_fen(fen: str) -> str:
    parts = fen.strip().split()
    if len(parts) >= 2:
        board, turn = parts[:2]
        castling = parts[2] if len(parts) > 2 else "-"
        ep = parts[3] if len(parts) > 3 else "-"
        halfmove = parts[4] if len(parts) > 4 else "0"
        fullmove = parts[5] if len(parts) > 5 else "1"
        return f"{board} {turn} {castling} {ep} {halfmove} {fullmove}"
    return fen.strip()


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
    return normalize_fen("".join(chars))

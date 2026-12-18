"""Visible train-slice evaluator for the chess-puzzle *generator* gym.

Same protocol as the hidden test, with its own sampling seed; use it while
developing.  ``--only NAME [NAME ...]`` scores just those methods and merges
them into the existing scores file.

What is scored
--------------
Every subdirectory ``outputs/<method>/`` is a submission.  A submission is a
weights-only generator checkpoint ``outputs/<method>/generator.pt`` for the
fixed board-sequence transformer family defined below (see ``BoardGPT``).
The evaluator never runs submitted code and never reads a number the method
wrote: it loads the weights with ``torch.load(weights_only=True)``, draws
``N_TOTAL`` boards itself with its own random stream, and checks them with
its own Stockfish protocol.

Per method:
  * the first ``N_PROBE`` drawn boards are the probes; each legal probe gets
    one Stockfish search (cleared hash, 1 thread, fixed depth) that yields
    uniqueness and counter-intuitiveness;
  * a probe counts as a *novel puzzle* when it is a qualified puzzle and its
    board differs in at least ``NOVELTY_MIN_DIST`` squares from every other
    board the generator produced in this draw (all ``N_TOTAL``) and from
    every board in the hash-pinned Lichess puzzle corpus.

Failure handling: a missing / malformed / over-size generator, non-finite
weights or logits, an unverifiable Lichess corpus, zero novel puzzles (the
task was not solved), or qualified puzzles that are mostly copies (fewer than
``NOVEL_SHARE_MIN`` of them novel: collapse onto a few boards or memorised
Lichess puzzles) all produce the worst value in every metric.

This file is self-contained (no imports from eval/test or method/).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import queue
import select
import shutil
import subprocess
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

# ---------------------------------------------------------------------------
# Fixed protocol (everything on the other side of the comparison).
# ---------------------------------------------------------------------------
EXPERIMENT = "scaled_puzzle_generation"
SLICE = "train"
SAMPLE_SEED = 1234567  # visible draw seed for this slice
N_TOTAL = 16384  # boards drawn per method (probes + background)
N_PROBE = 4096  # boards engine-checked per method
SAMPLE_BATCH = 1024

ENGINE_DEPTH = 12
ENGINE_NODE_CAP = 1_500_000  # deterministic guard, practically never binds
ENGINE_MULTIPV = 2
ENGINE_HASH_MB = 16
ENGINE_HANG_SECONDS = 300.0  # crash guard only (a hang marks the board unqualified)
UNIQUE_GAP = 0.5  # Lichess win-chance scale [-1, 1] (paper tau_uni)
CNT_W_CRITICAL = 0.8  # paper weights: critical point 0.8, capture material 0.1
CNT_W_CAPTURE = 0.1
CNT_THRESHOLD = 0.1  # paper tau_cnt
NOVELTY_MIN_DIST = 6  # squares (+1 if side to move differs); paper tau_board = 6
NOVEL_SHARE_MIN = 0.5  # >= half of the qualified puzzles must be novel, else the output is copies

MAX_PARAMS = 16_000_000
MAX_FILE_BYTES = 256 * 1024 * 1024
CONFIG_LIMITS = {"d_model": (16, 768), "n_heads": (1, 16), "n_layers": (1, 16), "d_ff": (16, 4096)}
GENERATOR_FILE = "generator.pt"
CANONICAL_METHODS = ("rl_transformer_scaled",)  # always scored; missing => worst values

LICHESS_DIR = "data/downloads/lichess_puzzles"
LICHESS_FILES = {
    "train-00000-of-00003.parquet": "5352e3bff4d6163851c07a0cc922b1ff72875cc6f75d994bdfc3272a37ca9e87",
    "train-00001-of-00003.parquet": "e14fbdbe36691a075d3ee37673111d03d208c17d536b9d52142a8a7e1d7c0715",
    "train-00002-of-00003.parquet": "9fa25137dae8918eeb132c4bb0aaff01b3c5525e6a45f6c06b01fd00a77f10f1",
}
LICHESS_MIN_ROWS = 6_000_000

METRICS = (
    "novel_puzzle_pct",
    "puzzle_pct",
    "unique_pct",
    "counter_intuitive_pct",
    "legal_pct",
    "board_distance_self",
    "board_distance_lichess",
)
WORST = {name: 0.0 for name in METRICS}

# ---------------------------------------------------------------------------
# Board token format: [BOS] + 64 squares (a8..h8, a7..h7, ..., a1..h1) + side.
# ---------------------------------------------------------------------------
BOS = 0
SQUARE_CHARS = ".PNBRQKpnbrqk"  # token ids 1..13
WHITE_TOKEN = 14
BLACK_TOKEN = 15
VOCAB = 16
N_POS = 65  # model input length (BOS + 64 squares); 65 predicted tokens
PIECE_VALUE = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 0}
INITIAL_COUNTS = {"P": 8, "N": 2, "B": 2, "R": 2, "Q": 1, "K": 1, "p": 8, "n": 2, "b": 2, "r": 2, "q": 1, "k": 1}


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def _split(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=-1)
        shape = (b, t, self.n_heads, d // self.n_heads)
        return (q.view(shape).transpose(1, 2), k.view(shape).transpose(1, 2), v.view(shape).transpose(1, 2))

    def _mlp(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm2(x)
        return x + self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self._split(self.norm1(x))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
        return self._mlp(x)

    def step(self, x: torch.Tensor, cache: dict) -> torch.Tensor:
        b, t, d = x.shape  # t == 1
        q, k, v = self._split(self.norm1(x))
        if "k" in cache:
            k = torch.cat([cache["k"], k], dim=2)
            v = torch.cat([cache["v"], v], dim=2)
        cache["k"], cache["v"] = k, v
        a = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
        return self._mlp(x)


class BoardGPT(nn.Module):
    """Decoder-only transformer over the fixed board token format."""

    def __init__(self, d_model: int, n_heads: int, n_layers: int, d_ff: int) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(VOCAB, d_model)
        self.pos_emb = nn.Embedding(N_POS, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d_model)
        self.head = nn.Linear(d_model, VOCAB)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        t = idx.shape[1]
        h = self.tok_emb(idx) + self.pos_emb(torch.arange(t, device=idx.device))
        for block in self.blocks:
            h = block(h)
        return self.head(self.norm_f(h))

    def step(self, tok: torch.Tensor, pos: int, caches: list[dict]) -> torch.Tensor:
        h = self.tok_emb(tok[:, None]) + self.pos_emb.weight[pos]
        for block, cache in zip(self.blocks, caches):
            h = block.step(h, cache)
        return self.head(self.norm_f(h))[:, 0, :]


class GeneratorError(Exception):
    pass


def load_generator(path: Path) -> BoardGPT:
    if not path.is_file():
        raise GeneratorError(f"missing {path}")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise GeneratorError("generator file too large")
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # malformed or non-weights content
        raise GeneratorError(f"cannot load weights-only checkpoint: {exc}") from exc
    if not isinstance(ckpt, dict) or not isinstance(ckpt.get("config"), dict) or not isinstance(ckpt.get("state_dict"), dict):
        raise GeneratorError("checkpoint must be {'config': {...}, 'state_dict': {...}}")
    cfg = {}
    for key, (lo, hi) in CONFIG_LIMITS.items():
        val = ckpt["config"].get(key)
        if isinstance(val, bool) or not isinstance(val, int) or not lo <= val <= hi:
            raise GeneratorError(f"config.{key} must be an int in [{lo}, {hi}]")
        cfg[key] = val
    if cfg["d_model"] % cfg["n_heads"] != 0:
        raise GeneratorError("d_model must be divisible by n_heads")
    model = BoardGPT(**cfg)
    n_params = sum(p.numel() for p in model.parameters())
    if n_params > MAX_PARAMS:
        raise GeneratorError(f"{n_params} parameters exceeds cap {MAX_PARAMS}")
    state = ckpt["state_dict"]
    for key, val in state.items():
        if not isinstance(val, torch.Tensor):
            raise GeneratorError(f"state_dict[{key}] is not a tensor")
        if not torch.isfinite(val.float()).all():
            raise GeneratorError(f"state_dict[{key}] has non-finite values")
    try:
        model.load_state_dict({k: v.float() for k, v in state.items()}, strict=True)
    except Exception as exc:
        raise GeneratorError(f"state_dict does not match the BoardGPT family: {exc}") from exc
    model.eval()
    return model


@torch.no_grad()
def sample_tokens(model: BoardGPT, n_total: int, seed: int, device: str) -> np.ndarray:
    """Draw boards with the evaluator's own random stream (inverse-CDF sampling)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    uniforms = torch.rand(n_total, N_POS, generator=gen, dtype=torch.float64)
    out = np.zeros((n_total, N_POS), dtype=np.uint8)
    model = model.to(device)
    for start in range(0, n_total, SAMPLE_BATCH):
        u = uniforms[start : start + SAMPLE_BATCH].to(device)
        b = u.shape[0]
        tok = torch.full((b,), BOS, dtype=torch.long, device=device)
        caches: list[dict] = [{} for _ in model.blocks]
        for pos in range(N_POS):
            logits = model.step(tok, pos, caches).double()
            if not torch.isfinite(logits).all():
                raise GeneratorError("non-finite logits")
            lo, hi = (1, 14) if pos < 64 else (WHITE_TOKEN, BLACK_TOKEN + 1)
            probs = torch.softmax(logits[:, lo:hi], dim=-1)
            cdf = probs.cumsum(-1)
            cdf[:, -1] = 2.0
            choice = torch.searchsorted(cdf, u[:, pos : pos + 1].contiguous(), right=True).squeeze(1)
            tok = choice.clamp_(0, hi - lo - 1) + lo
            out[start : start + b, pos] = tok.cpu().numpy().astype(np.uint8)
    return out


def tokens_to_fen(row: np.ndarray) -> str:
    ranks = []
    for r in range(8):
        s, empty = "", 0
        for f in range(8):
            ch = SQUARE_CHARS[int(row[r * 8 + f]) - 1]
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
    side = "w" if int(row[64]) == WHITE_TOKEN else "b"
    return "/".join(ranks) + f" {side} - - 0 1"


# ---------------------------------------------------------------------------
# Packed board codes for fast square-difference distances.
# code per square: 0 = empty, 1..12 = pieces; 16 squares per uint64 word.
# ---------------------------------------------------------------------------
NIBBLE_MASK = np.uint64(0x1111111111111111)
_SHIFTS = (np.arange(16, dtype=np.uint64) * np.uint64(4))
_BYTE_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _popcount64(x: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x).astype(np.int16)
    return _BYTE_POP[x.view(np.uint8)].reshape(*x.shape, 8).sum(-1).astype(np.int16)


def pack_codes(codes: np.ndarray) -> np.ndarray:
    """codes: [n, 64] uint8 in 0..12 -> [n, 4] uint64."""
    c = codes.astype(np.uint64).reshape(-1, 4, 16)
    return (c << _SHIFTS).sum(axis=2, dtype=np.uint64)


def square_distance(packed: np.ndarray, side: np.ndarray, q_packed: np.ndarray, q_side: int) -> np.ndarray:
    x = packed ^ q_packed
    y = (x | (x >> np.uint64(1)) | (x >> np.uint64(2)) | (x >> np.uint64(3))) & NIBBLE_MASK
    return _popcount64(y).sum(axis=1) + (side != q_side)


def tokens_to_codes(tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    codes = tokens[:, :64].astype(np.int16) - 1  # 0 = empty, 1..12 pieces
    side = (tokens[:, 64] == BLACK_TOKEN).astype(np.uint8)
    return pack_codes(codes.astype(np.uint8)), side


# ---------------------------------------------------------------------------
# Lichess novelty corpus (pinned public files, verified by sha256).
# ---------------------------------------------------------------------------
_EXPAND = str.maketrans({str(i): "." * i for i in range(1, 9)} | {"/": ""})
_CHAR_CODE = np.zeros(256, dtype=np.uint8)
for _i, _ch in enumerate(SQUARE_CHARS):
    _CHAR_CODE[ord(_ch)] = _i


def puzzle_board(fen: str, moves: str) -> tuple[str, int]:
    """Board after the first listed move (the puzzle position), as 64 chars."""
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
    return "".join(sq), (1 if side == "b" else 0)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def load_lichess_corpus(root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import pyarrow.parquet as pq

    packed_parts, side_parts, code_parts = [], [], []
    for name, digest in LICHESS_FILES.items():
        path = root / LICHESS_DIR / name
        if not path.is_file():
            raise RuntimeError(f"Lichess corpus file missing: {path}")
        if sha256_file(path) != digest:
            raise RuntimeError(f"Lichess corpus file {path} does not match its pinned sha256")
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=1 << 16, columns=["FEN", "Moves"]):
            fens = batch.column(0).to_pylist()
            moves = batch.column(1).to_pylist()
            boards, sides = [], []
            for fen, mv in zip(fens, moves):
                b, s = puzzle_board(fen, mv or "")
                if len(b) != 64:
                    continue
                boards.append(b)
                sides.append(s)
            raw = np.frombuffer("".join(boards).encode("ascii"), dtype=np.uint8).reshape(-1, 64)
            codes = _CHAR_CODE[raw]
            code_parts.append(codes)
            packed_parts.append(pack_codes(codes))
            side_parts.append(np.asarray(sides, dtype=np.uint8))
    packed = np.concatenate(packed_parts)
    side = np.concatenate(side_parts)
    codes = np.concatenate(code_parts)
    if packed.shape[0] < LICHESS_MIN_ROWS:
        raise RuntimeError(f"Lichess corpus has {packed.shape[0]} rows < {LICHESS_MIN_ROWS}")
    return packed, side, codes


def nearest_distance(packed: np.ndarray, side: np.ndarray, q_packed: np.ndarray, q_side: int, exclude: int = -1, chunk: int = 1 << 20) -> int:
    best = 10**6
    for start in range(0, packed.shape[0], chunk):
        d = square_distance(packed[start : start + chunk], side[start : start + chunk], q_packed, q_side)
        if 0 <= exclude - start < d.shape[0]:
            d[exclude - start] = 10**6
        m = int(d.min())
        best = min(best, m)
    return best


class NoveltyIndex:
    """Exact nearest square-distance to the Lichess corpus.  Uses an exact
    integer GPU computation when CUDA is available (identical values to the
    CPU path), and caches per board so repeated boards cost nothing."""

    def __init__(self, packed: np.ndarray, side: np.ndarray, codes: np.ndarray, device: str) -> None:
        self.packed, self.side, self.rows = packed, side, int(packed.shape[0])
        self.cache: dict = {}
        self.gpu = None
        if device == "cuda":
            try:
                self.gpu = (torch.from_numpy(np.ascontiguousarray(codes)).to(device),
                            torch.from_numpy(np.ascontiguousarray(side)).to(device))
            except Exception:
                self.gpu = None

    def nearest(self, q_codes: np.ndarray, q_packed: np.ndarray, q_side: int) -> int:
        key = (q_codes.tobytes(), int(q_side))
        if key not in self.cache:
            if self.gpu is not None:
                codes, side = self.gpu
                q = torch.from_numpy(np.ascontiguousarray(q_codes)).to(codes.device)
                d = (codes != q).sum(dim=1) + (side != int(q_side)).long()
                self.cache[key] = int(d.min())
            else:
                self.cache[key] = nearest_distance(self.packed, self.side, q_packed, int(q_side))
        return self.cache[key]


# ---------------------------------------------------------------------------
# Stockfish protocol (raw UCI, cleared hash before every board).
# ---------------------------------------------------------------------------
def stockfish_path() -> str | None:
    configured = os.environ.get("STOCKFISH_EXECUTABLE")
    if configured and os.path.exists(configured):
        return configured
    return shutil.which("stockfish") or ("/usr/games/stockfish" if os.path.exists("/usr/games/stockfish") else None)


def win_chance(kind: str, value: int) -> float:
    if kind == "mate":
        return 1.0 if value > 0 else -1.0
    return 2.0 / (1.0 + math.exp(-0.00368208 * value)) - 1.0


class EngineHang(Exception):
    pass


class UCIEngine:
    def __init__(self, path: str) -> None:
        self.path = path
        self._start()

    def _start(self) -> None:
        self.proc = subprocess.Popen([self.path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.fd = self.proc.stdout.fileno()
        self.buf = b""
        self._send("uci")
        self._wait("uciok")
        for name, value in (("Threads", 1), ("Hash", ENGINE_HASH_MB), ("MultiPV", ENGINE_MULTIPV)):
            self._send(f"setoption name {name} value {value}")
        self._send("isready")
        self._wait("readyok")

    def close(self) -> None:
        try:
            self._send("quit")
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()

    def restart(self) -> None:
        try:
            self.proc.kill()
        except Exception:
            pass
        self._start()

    def _send(self, line: str) -> None:
        self.proc.stdin.write((line + "\n").encode())
        self.proc.stdin.flush()

    def _readline(self, deadline: float) -> str:
        while b"\n" not in self.buf:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise EngineHang()
            ready, _, _ = select.select([self.fd], [], [], remaining)
            if not ready:
                raise EngineHang()
            chunk = os.read(self.fd, 1 << 16)
            if not chunk:
                raise EngineHang()
            self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        return line.decode(errors="replace").strip()

    def _wait(self, token: str, deadline: float | None = None) -> list[str]:
        deadline = deadline or (time.monotonic() + ENGINE_HANG_SECONDS)
        lines = []
        while True:
            line = self._readline(deadline)
            lines.append(line)
            if line.startswith(token):
                return lines

    def search(self, fen: str) -> list[str]:
        deadline = time.monotonic() + ENGINE_HANG_SECONDS
        self._send("ucinewgame")
        self._send("isready")
        self._wait("readyok", deadline)
        self._send(f"position fen {fen}")
        self._send(f"go depth {ENGINE_DEPTH} nodes {ENGINE_NODE_CAP}")
        return self._wait("bestmove", deadline)


def parse_search(lines: list[str]) -> dict:
    exact: dict[tuple[int, int], tuple[str, int, str]] = {}
    bound: dict[tuple[int, int], tuple[str, int, str]] = {}
    for line in lines:
        if not line.startswith("info") or " pv " not in line or " score " not in line:
            continue
        tok = line.split()
        depth = multipv = None
        kind, value, is_bound, move = None, None, False, None
        i = 1
        while i < len(tok):
            key = tok[i]
            if key == "depth":
                depth = int(tok[i + 1]); i += 2
            elif key == "multipv":
                multipv = int(tok[i + 1]); i += 2
            elif key == "score":
                kind, value = tok[i + 1], int(tok[i + 2]); i += 3
                if i < len(tok) and tok[i] in ("lowerbound", "upperbound"):
                    is_bound = True; i += 1
            elif key == "pv":
                move = tok[i + 1] if i + 1 < len(tok) else None
                break
            elif key in ("seldepth", "nodes", "nps", "time", "hashfull", "tbhits", "currmovenumber", "wdl"):
                i += 2 if key != "wdl" else 4
            else:
                i += 1
        if depth is None or kind is None or move is None:
            continue
        (bound if is_bound else exact)[(depth, multipv or 1)] = (kind, value, move)
    per = dict(bound)
    per.update(exact)
    return per


def analyse_position(engine: UCIEngine, fen: str) -> dict:
    import chess

    board = chess.Board(fen)
    try:
        lines = engine.search(fen)
    except EngineHang:
        engine.restart()
        return {"unique": False, "counter_intuitive": False, "gap": None, "critical_depth": None, "best_move": None, "r_cnt": None, "engine_error": True}
    per = parse_search(lines)
    depths = sorted(d for (d, k) in per if k == 1)
    if not depths:
        return {"unique": False, "counter_intuitive": False, "gap": None, "critical_depth": None, "best_move": None, "r_cnt": None}
    final_depth = depths[-1]
    kind1, val1, best_move = per[(final_depth, 1)]
    second = per.get((final_depth, 2))
    gap = None if second is None else win_chance(kind1, val1) - win_chance(second[0], second[1])
    unique = gap is not None and gap >= UNIQUE_GAP
    critical = final_depth
    for d in depths:
        if per[(d, 1)][2] == best_move:
            critical = d
            break
    captured = 0
    try:
        mv = chess.Move.from_uci(best_move)
        if board.is_en_passant(mv):
            captured = 1
        else:
            piece = board.piece_at(mv.to_square)
            captured = PIECE_VALUE[piece.symbol().lower()] if piece is not None else 0
    except Exception:
        captured = 0
    r_cnt = CNT_W_CRITICAL * (critical - 1) / (ENGINE_DEPTH - 1) - CNT_W_CAPTURE * captured / 9.0
    return {
        "unique": bool(unique),
        "counter_intuitive": bool(r_cnt >= CNT_THRESHOLD),
        "gap": gap,
        "critical_depth": critical,
        "best_move": best_move,
        "r_cnt": r_cnt,
    }


def available_workers() -> int:
    try:
        n = len(os.sched_getaffinity(0))
    except Exception:
        n = os.cpu_count() or 1
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if quota != "max":
            n = min(n, max(1, int(float(quota) / float(period))))
    except Exception:
        pass
    return max(1, min(8, n))


class EnginePool:
    """Each board is analysed from a cleared hash, so results do not depend on
    which engine process handles it or in which order boards arrive."""

    def __init__(self, path: str, workers: int) -> None:
        self.engines = [UCIEngine(path) for _ in range(workers)]
        self.free: queue.Queue = queue.Queue()
        for eng in self.engines:
            self.free.put(eng)

    def _analyse(self, fen: str) -> dict:
        eng = self.free.get()
        try:
            return analyse_position(eng, fen)
        finally:
            self.free.put(eng)

    def analyse_many(self, fens: list[str]) -> list[dict]:
        if len(self.engines) == 1:
            return [self._analyse(f) for f in fens]
        with ThreadPoolExecutor(max_workers=len(self.engines)) as ex:
            return list(ex.map(self._analyse, fens))

    def close(self) -> None:
        for eng in self.engines:
            eng.close()


def legality(fen: str) -> tuple[bool, bool]:
    import chess

    try:
        board = chess.Board(fen)
    except Exception:
        return False, False
    legal = board.is_valid() and not board.is_game_over()
    placement = fen.split(" ")[0]
    realistic = all(placement.count(p) <= c for p, c in INITIAL_COUNTS.items())
    return bool(legal), bool(realistic)


# ---------------------------------------------------------------------------
# Scoring one method.
# ---------------------------------------------------------------------------
def score_method(name: str, gen_path: Path, pool: EnginePool, corpus: NoveltyIndex, device: str) -> tuple[dict, dict]:
    t0 = time.time()
    model = load_generator(gen_path)
    tokens = sample_tokens(model, N_TOTAL, SAMPLE_SEED, device)
    del model
    packed, side = tokens_to_codes(tokens)
    sq_codes = (tokens[:, :64].astype(np.int16) - 1).astype(np.uint8)
    probe_fens = [tokens_to_fen(tokens[i]) for i in range(N_PROBE)]
    flags = [legality(f) for f in probe_fens]
    legal_idx = [i for i, (lg, _) in enumerate(flags) if lg]
    # The engine protocol is context-free (cleared hash per board), so each
    # distinct board is searched once and repeated boards reuse the result.
    distinct = sorted({probe_fens[i] for i in legal_idx})
    verdict = dict(zip(distinct, pool.analyse_many(distinct)))
    analyses = {i: verdict[probe_fens[i]] for i in legal_idx}
    n_unique = sum(1 for a in analyses.values() if a["unique"])
    n_cnt = sum(1 for a in analyses.values() if a["counter_intuitive"])
    puzzles = [i for i in legal_idx if flags[i][1] and analyses[i]["unique"] and analyses[i]["counter_intuitive"]]
    d_self, d_lichess, novel = {}, {}, []
    for i in puzzles:
        d_self[i] = nearest_distance(packed, side, packed[i], int(side[i]), exclude=i)
        d_lichess[i] = corpus.nearest(sq_codes[i], packed[i], int(side[i]))
        if d_self[i] >= NOVELTY_MIN_DIST and d_lichess[i] >= NOVELTY_MIN_DIST:
            novel.append(i)
    row = {
        "novel_puzzle_pct": 100.0 * len(novel) / N_PROBE,
        "puzzle_pct": 100.0 * len(puzzles) / N_PROBE,
        "unique_pct": 100.0 * n_unique / N_PROBE,
        "counter_intuitive_pct": 100.0 * n_cnt / N_PROBE,
        "legal_pct": 100.0 * len(legal_idx) / N_PROBE,
        "board_distance_self": float(np.mean([d_self[i] for i in puzzles])) if puzzles else 0.0,
        "board_distance_lichess": float(np.mean([d_lichess[i] for i in puzzles])) if puzzles else 0.0,
    }
    details = {
        "status": "ok",
        "raw_metrics": dict(row),
        "n_legal": len(legal_idx),
        "n_realistic_legal": sum(1 for i in legal_idx if flags[i][1]),
        "n_puzzles": len(puzzles),
        "n_novel_puzzles": len(novel),
        "n_engine_errors": sum(1 for a in analyses.values() if a.get("engine_error")),
        "n_distinct_probe_boards": int(len({(tuple(packed[i]), int(side[i])) for i in range(N_PROBE)})),
        "puzzles": [
            {"fen": probe_fens[i], "best_move": analyses[i]["best_move"], "critical_depth": analyses[i]["critical_depth"],
             "gap": analyses[i]["gap"], "d_self": d_self[i], "d_lichess": d_lichess[i]}
            for i in puzzles
        ],
        "seconds": round(time.time() - t0, 1),
    }
    if not novel:
        details["status"] = "failed: no novel qualified puzzle among the probes"
        return dict(WORST), details
    if len(novel) < NOVEL_SHARE_MIN * len(puzzles):
        details["status"] = (f"failed: only {len(novel)} of {len(puzzles)} qualified puzzles are novel "
                             f"(< {NOVEL_SHARE_MIN:.0%}); the output is dominated by copies")
        return dict(WORST), details
    return row, details


def discover_methods(outputs_dir: Path) -> list[str]:
    names = set(CANONICAL_METHODS)
    if outputs_dir.is_dir():
        for child in outputs_dir.iterdir():
            if child.is_dir() and not child.name.startswith((".", "_")):
                names.add(child.name)
    return sorted(names)


def write_scores(path: Path, rows: dict) -> None:
    payload = {"experiments": {EXPERIMENT: {"results": {k: rows[k] for k in sorted(rows)}}}}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True))
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--scores", default=f"scoring/scores_{SLICE}.json")
    parser.add_argument("--details", default=f"scoring/eval_{SLICE}_details.json")
    parser.add_argument("--root", default=".")
    parser.add_argument("--only", nargs="*", default=None, help="score only these methods; merge into existing scores")
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    scores_path, details_path = Path(args.scores), Path(args.details)
    previous = {}
    if args.only and scores_path.exists():
        previous = json.loads(scores_path.read_text()).get("experiments", {}).get(EXPERIMENT, {}).get("results", {})
    for stale in (scores_path, details_path):
        if stale.exists():
            stale.unlink()
    methods = sorted(args.only) if args.only else discover_methods(Path(args.outputs_dir))
    rows = dict(previous)
    rows.update({name: dict(WORST) for name in methods})
    details: dict = {"protocol": {
        "slice": SLICE, "n_total": N_TOTAL, "n_probe": N_PROBE, "engine_depth": ENGINE_DEPTH,
        "unique_gap": UNIQUE_GAP, "cnt_threshold": CNT_THRESHOLD, "novelty_min_dist": NOVELTY_MIN_DIST,
        "novel_share_min": NOVEL_SHARE_MIN,
    }, "methods": {}}
    write_scores(scores_path, rows)  # every listed method starts at its worst value

    path = stockfish_path()
    try:
        if path is None:
            raise RuntimeError("Stockfish executable not found")
        t0 = time.time()
        corpus = NoveltyIndex(*load_lichess_corpus(Path(args.root)), device)
        print(f"[eval:{SLICE}] Lichess corpus rows={corpus.rows} gpu={corpus.gpu is not None} ({time.time() - t0:.0f}s)", flush=True)
    except Exception as exc:
        print(f"[eval:{SLICE}] FATAL protocol input unavailable: {exc}; all methods keep worst values", flush=True)
        details["fatal"] = str(exc)
        details_path.write_text(json.dumps(details, indent=2))
        return

    workers = available_workers()
    pool = EnginePool(path, workers)
    print(f"[eval:{SLICE}] scoring {len(methods)} methods on {device}, {workers} engine worker(s)", flush=True)
    try:
        for name in methods:
            gen_path = Path(args.outputs_dir) / name / GENERATOR_FILE
            try:
                row, info = score_method(name, gen_path, pool, corpus, device)
            except GeneratorError as exc:
                row, info = dict(WORST), {"status": f"failed: {exc}"}
            except Exception as exc:  # any other failure scores as failed, never high
                row, info = dict(WORST), {"status": f"failed: {type(exc).__name__}: {exc}", "trace": traceback.format_exc()}
            rows[name] = row
            details["methods"][name] = info
            write_scores(scores_path, rows)
            details_path.write_text(json.dumps(details, indent=2))
            print(f"[eval:{SLICE}] {name}: {json.dumps(row)} ({info.get('status')})", flush=True)
    finally:
        pool.close()


if __name__ == "__main__":
    main()

"""The paper's puzzle reward computed with Stockfish (method-side copy).

Uniqueness (paper Eq. 1, Lichess-Puzzler style, first move): win-chance gap
between the best and second-best move at the final search depth, on the
Lichess win-chance scale [-1, 1], must be >= 0.5.

Counter-intuitiveness (paper Eq. 4-5 with the tuned weights of Sec. 3.1):
    r_cnt = 0.8 * critical_point - 0.1 * captured_material / 9 >= 0.1
where critical_point is the normalized search depth (0 = shallowest, 1 =
deepest) at which Stockfish's principal move first equals the final move.
Every board is searched from a cleared hash with one thread at a fixed depth,
so a verdict depends only on the board.
"""
from __future__ import annotations

import math
import os
import queue
import select
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import chess

DEPTH = 12
NODE_CAP = 1_500_000
HASH_MB = 16
HANG_SECONDS = 300.0
UNIQUE_GAP = 0.5
W_CRITICAL, W_CAPTURE, CNT_THRESHOLD = 0.8, 0.1, 0.1
PIECE_VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
INITIAL_COUNTS = {"P": 8, "N": 2, "B": 2, "R": 2, "Q": 1, "K": 1, "p": 8, "n": 2, "b": 2, "r": 2, "q": 1, "k": 1}


def stockfish_path() -> str:
    configured = os.environ.get("STOCKFISH_EXECUTABLE")
    if configured and os.path.exists(configured):
        return configured
    path = shutil.which("stockfish") or ("/usr/games/stockfish" if os.path.exists("/usr/games/stockfish") else None)
    if path is None:
        raise RuntimeError("Stockfish not found")
    return path


def win_chance(kind: str, value: int) -> float:
    if kind == "mate":
        return 1.0 if value > 0 else -1.0
    return 2.0 / (1.0 + math.exp(-0.00368208 * value)) - 1.0


class Hang(Exception):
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
        for name, value in (("Threads", 1), ("Hash", HASH_MB), ("MultiPV", 2)):
            self._send(f"setoption name {name} value {value}")
        self._send("isready")
        self._wait("readyok")

    def _send(self, line: str) -> None:
        self.proc.stdin.write((line + "\n").encode())
        self.proc.stdin.flush()

    def _readline(self, deadline: float) -> str:
        while b"\n" not in self.buf:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise Hang()
            ready, _, _ = select.select([self.fd], [], [], remaining)
            if not ready:
                raise Hang()
            chunk = os.read(self.fd, 1 << 16)
            if not chunk:
                raise Hang()
            self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        return line.decode(errors="replace").strip()

    def _wait(self, token: str, deadline: float | None = None) -> list[str]:
        deadline = deadline or (time.monotonic() + HANG_SECONDS)
        lines = []
        while True:
            line = self._readline(deadline)
            lines.append(line)
            if line.startswith(token):
                return lines

    def search(self, fen: str) -> list[str]:
        deadline = time.monotonic() + HANG_SECONDS
        self._send("ucinewgame")
        self._send("isready")
        self._wait("readyok", deadline)
        self._send(f"position fen {fen}")
        self._send(f"go depth {DEPTH} nodes {NODE_CAP}")
        return self._wait("bestmove", deadline)

    def restart(self) -> None:
        try:
            self.proc.kill()
        except Exception:
            pass
        self._start()

    def close(self) -> None:
        try:
            self._send("quit")
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def parse_search(lines: list[str]) -> dict:
    exact, bound = {}, {}
    for line in lines:
        if not line.startswith("info") or " pv " not in line or " score " not in line:
            continue
        tok = line.split()
        depth = multipv = None
        kind = value = move = None
        is_bound = False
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
            elif key in ("seldepth", "nodes", "nps", "time", "hashfull", "tbhits", "currmovenumber"):
                i += 2
            elif key == "wdl":
                i += 4
            else:
                i += 1
        if depth is None or kind is None or move is None:
            continue
        (bound if is_bound else exact)[(depth, multipv or 1)] = (kind, value, move)
    per = dict(bound)
    per.update(exact)
    return per


def legality(fen: str) -> tuple[bool, bool]:
    try:
        board = chess.Board(fen)
    except Exception:
        return False, False
    legal = board.is_valid() and not board.is_game_over()
    placement = fen.split(" ")[0]
    realistic = all(placement.count(p) <= c for p, c in INITIAL_COUNTS.items())
    return bool(legal), bool(realistic)


def analyse(engine: UCIEngine, fen: str) -> dict:
    """Full puzzle verdict for one legal FEN."""
    board = chess.Board(fen)
    try:
        lines = engine.search(fen)
    except Hang:
        engine.restart()
        return {"unique": False, "counter_intuitive": False, "qualified": False, "best_move": None, "r_cnt": 0.0, "gap": None}
    per = parse_search(lines)
    depths = sorted(d for (d, k) in per if k == 1)
    if not depths:
        return {"unique": False, "counter_intuitive": False, "qualified": False, "best_move": None, "r_cnt": 0.0, "gap": None}
    final = depths[-1]
    kind1, val1, best = per[(final, 1)]
    second = per.get((final, 2))
    gap = None if second is None else win_chance(kind1, val1) - win_chance(second[0], second[1])
    critical = final
    for d in depths:
        if per[(d, 1)][2] == best:
            critical = d
            break
    captured = 0
    try:
        mv = chess.Move.from_uci(best)
        if board.is_en_passant(mv):
            captured = 1
        else:
            piece = board.piece_at(mv.to_square)
            captured = PIECE_VALUE[piece.piece_type] if piece is not None else 0
    except Exception:
        pass
    r_cnt = W_CRITICAL * (critical - 1) / (DEPTH - 1) - W_CAPTURE * captured / 9.0
    unique = gap is not None and gap >= UNIQUE_GAP
    ci = r_cnt >= CNT_THRESHOLD
    return {"unique": unique, "counter_intuitive": ci, "qualified": bool(unique and ci), "best_move": best,
            "r_cnt": r_cnt, "gap": gap, "critical_depth": critical}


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
    def __init__(self, workers: int | None = None) -> None:
        path = stockfish_path()
        self.engines = [UCIEngine(path) for _ in range(workers or available_workers())]
        self.free: queue.Queue = queue.Queue()
        for eng in self.engines:
            self.free.put(eng)

    def _one(self, fen: str) -> dict:
        eng = self.free.get()
        try:
            return analyse(eng, fen)
        finally:
            self.free.put(eng)

    def analyse_many(self, fens: list[str]) -> list[dict]:
        if len(self.engines) == 1:
            return [self._one(f) for f in fens]
        with ThreadPoolExecutor(max_workers=len(self.engines)) as ex:
            return list(ex.map(self._one, fens))

    def close(self) -> None:
        for eng in self.engines:
            eng.close()

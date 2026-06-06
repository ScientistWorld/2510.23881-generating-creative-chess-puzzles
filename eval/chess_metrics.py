from __future__ import annotations

import atexit
import math
import os
import shutil
from functools import lru_cache

import chess
import chess.engine

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}

_ENGINE: chess.engine.SimpleEngine | None = None
_ENGINE_PATH: str | None = None
_ENGINE_ATEXIT_REGISTERED = False


def close_engine() -> None:
    global _ENGINE, _ENGINE_PATH
    engine = _ENGINE
    _ENGINE = None
    _ENGINE_PATH = None
    if engine is None:
        return
    try:
        close = getattr(engine, "close", None)
        if close is not None:
            close()
        else:
            engine.quit()
    except Exception:
        pass


def get_engine() -> chess.engine.SimpleEngine | None:
    global _ENGINE, _ENGINE_PATH, _ENGINE_ATEXIT_REGISTERED
    path = stockfish_path()
    if not path:
        return None
    if _ENGINE is None or _ENGINE_PATH != path:
        close_engine()
        _ENGINE = chess.engine.SimpleEngine.popen_uci(path)
        _ENGINE_PATH = path
        if not _ENGINE_ATEXIT_REGISTERED:
            atexit.register(close_engine)
            _ENGINE_ATEXIT_REGISTERED = True
    return _ENGINE


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def board_part(fen: str) -> str:
    return fen.split()[0] if fen.split() else fen


def nearest_board_distance(fen: str, corpus: list[str]) -> int:
    if not corpus:
        return 0
    src = board_part(fen)
    return min(levenshtein(src, board_part(other)) for other in corpus)


def stockfish_path() -> str | None:
    configured = os.environ.get("STOCKFISH_EXECUTABLE")
    if configured:
        return configured
    return shutil.which("stockfish") or ("/usr/games/stockfish" if os.path.exists("/usr/games/stockfish") else None)


def score_to_win_chance(score: chess.engine.Score) -> float:
    """Convert a side-relative python-chess Score into a [0, 1] win proxy."""
    if score.is_mate():
        mate = score.mate()
        return 1.0 if mate and mate > 0 else 0.0
    cp = max(min(score.score(mate_score=100000) or 0, 2000), -2000)
    return 1.0 / (1.0 + math.exp(-0.004 * cp))


def static_eval(board: chess.Board) -> float:
    material = 0
    for piece_type, value in PIECE_VALUES.items():
        material += len(board.pieces(piece_type, chess.WHITE)) * value
        material -= len(board.pieces(piece_type, chess.BLACK)) * value
    return 1.0 / (1.0 + math.exp(-0.25 * material))


def heuristic_analysis(board: chess.Board, depth: int, multipv: int = 2) -> list[dict]:
    scored = []
    for move in list(board.legal_moves):
        child = board.copy()
        capture_bonus = PIECE_VALUES.get(board.piece_type_at(move.to_square), 0)
        child.push(move)
        value = static_eval(child)
        if board.turn == chess.BLACK:
            value = 1.0 - value
        scored.append({"pv": [move], "win": value + 0.01 * capture_bonus})
    scored.sort(key=lambda item: item["win"], reverse=True)
    return scored[:multipv]


def engine_analysis(board: chess.Board, depth: int, multipv: int = 2) -> list[dict]:
    engine = get_engine()
    if engine is None:
        return heuristic_analysis(board, depth, multipv)
    try:
        infos = engine.analyse(board, chess.engine.Limit(depth=depth), multipv=multipv)
    except Exception:
        close_engine()
        return heuristic_analysis(board, depth, multipv)
    if isinstance(infos, dict):
        infos = [infos]
    results = []
    for info in infos:
        pv = info.get("pv", [])
        score = info.get("score")
        if pv and score is not None:
            win = score_to_win_chance(score.pov(board.turn))
            results.append({"pv": pv, "win": win})
    return results or heuristic_analysis(board, depth, multipv)


def capture_penalty(board: chess.Board, move: chess.Move | None) -> float:
    if move is None:
        return 0.0
    captured = board.piece_type_at(move.to_square)
    return -PIECE_VALUES.get(captured, 0) / 9.0


@lru_cache(maxsize=4096)
def evaluate_fen_cached(fen: str, max_depth: int) -> tuple:
    try:
        board = chess.Board(fen)
        if not board.is_valid() or board.is_game_over():
            return (False, False, False, 0.0, 0.0, 0, "")
    except Exception:
        return (False, False, False, 0.0, 0.0, 0, "")
    final = engine_analysis(board, max_depth, multipv=2)
    if not final:
        return (True, False, False, 0.0, 0.0, 0, "")
    best = final[0]
    second_win = final[1]["win"] if len(final) > 1 else 0.0
    uniqueness_gap = max(0.0, best["win"] - second_win)
    final_move = best["pv"][0] if best["pv"] else None
    critical_depth = max_depth
    for depth in range(1, max_depth + 1):
        info = engine_analysis(board, depth, multipv=1)
        move = info[0]["pv"][0] if info and info[0]["pv"] else None
        if move == final_move:
            critical_depth = depth
            break
    # Critical-depth reward should be zero when shallow depth already finds
    # the final move. It grows only when deeper search is needed.
    cp_feature = (critical_depth - 1) / max(1, max_depth - 1)
    r_cnt = 0.8 * cp_feature + 0.1 * capture_penalty(board, final_move)
    unique = uniqueness_gap >= 0.5
    counter = r_cnt >= 0.1
    return (True, unique, counter, uniqueness_gap, r_cnt, critical_depth, final_move.uci() if final_move else "")


def evaluate_fen(fen: str, max_depth: int = 3) -> dict:
    legal, unique, counter, gap, r_cnt, critical_depth, best_move = evaluate_fen_cached(fen, max_depth)
    return {
        "fen": fen,
        "legal": legal,
        "unique": unique,
        "counter_intuitive": counter,
        "qualified_puzzle": bool(legal and unique and counter),
        "uniqueness_gap": gap,
        "counter_intuitive_reward": r_cnt,
        "critical_depth": critical_depth,
        "best_move": best_move,
    }

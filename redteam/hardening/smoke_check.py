"""Fast pipeline smoke check run at the start of the hardening job."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "method"))


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    import chess
    import numpy as np
    import pyarrow.parquet as pq
    import torch

    try:
        import rapidfuzz  # noqa: F401
        print("[smoke] rapidfuzz ok")
    except Exception:
        print("[smoke] rapidfuzz missing (pure-python Levenshtein fallback)")
    print(f"[smoke] numpy {np.__version__} bitwise_count={hasattr(np, 'bitwise_count')} torch {torch.__version__} cuda={torch.cuda.is_available()}")
    ev_test = load_module(ROOT / "eval/test/evaluate.py", "ev_test")
    ev_train = load_module(ROOT / "eval/train/evaluate.py", "ev_train")
    import board_gpt
    import engine_reward
    import lichess_data

    sf = ev_test.stockfish_path()
    out = subprocess.run([sf], input="uci\nquit\n", capture_output=True, text=True).stdout
    print("[smoke] stockfish:", [l for l in out.splitlines() if l.startswith("id name")])
    print("[smoke] workers:", ev_test.available_workers())

    # 1. first-move application matches python-chess.
    pf = pq.ParquetFile(ROOT / "data/downloads/lichess_puzzles/train-00000-of-00003.parquet")
    batch = next(pf.iter_batches(batch_size=5000, columns=["FEN", "Moves"]))
    bad = 0
    for fen, mv in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist()):
        b = chess.Board(fen)
        b.push_uci(mv.split()[0])
        ref = "".join((b.piece_at(chess.square(f, 7 - r)).symbol() if b.piece_at(chess.square(f, 7 - r)) else ".") for r in range(8) for f in range(8))
        mine, side = ev_test.puzzle_board(fen, mv)
        mine2, side2 = lichess_data.puzzle_board(fen, mv)
        if mine != ref or side != (1 if b.turn == chess.BLACK else 0) or mine2 != ref or side2 != ("b" if b.turn == chess.BLACK else "w"):
            bad += 1
    print(f"[smoke] puzzle_board mismatches: {bad}/5000")
    assert bad == 0

    # 2. engine verdicts agree between eval copies and method copy, and are order independent.
    fens = [lichess_data.board_to_fen(*lichess_data.puzzle_board(f, m)) for f, m in zip(batch.column(0).to_pylist()[:40], batch.column(1).to_pylist()[:40])]
    pool_t = ev_test.EnginePool(sf, 1)
    pool_r = ev_train.EnginePool(sf, 1)
    pool_m = engine_reward.EnginePool(1)
    t0 = time.time()
    vt = pool_t.analyse_many(fens)
    print(f"[smoke] 40 engine checks in {time.time() - t0:.1f}s")
    vt_rev = pool_t.analyse_many(fens[::-1])[::-1]
    vr = pool_r.analyse_many(fens)
    vm = pool_m.analyse_many(fens)
    for a, b, c, d in zip(vt, vt_rev, vr, vm):
        assert (a["unique"], a["counter_intuitive"], a["best_move"]) == (b["unique"], b["counter_intuitive"], b["best_move"])
        assert (a["unique"], a["counter_intuitive"], a["best_move"]) == (c["unique"], c["counter_intuitive"], c["best_move"])
        assert (a["unique"], a["counter_intuitive"], a["best_move"]) == (d["unique"], d["counter_intuitive"], d["best_move"])
    print(f"[smoke] engine agree; lichess sample unique={sum(v['unique'] for v in vt)} ci={sum(v['counter_intuitive'] for v in vt)} qualified={sum(v['unique'] and v['counter_intuitive'] for v in vt)}/40")
    for p in (pool_t, pool_r):
        p.close()
    pool_m.close()

    # 3. architecture: method export loads in both evaluators; KV-cache step == full forward.
    torch.manual_seed(0)
    m = board_gpt.BoardGPT(64, 4, 2, 128)
    tmp = ROOT / "tmp/smoke"
    tmp.mkdir(parents=True, exist_ok=True)
    board_gpt.export_generator(m, tmp / "generator.pt")
    g1 = ev_test.load_generator(tmp / "generator.pt")
    g2 = ev_train.load_generator(tmp / "generator.pt")
    seq = torch.randint(1, 14, (4, 65))
    seq[:, 0] = 0
    full = g1(seq)
    caches = [{} for _ in g1.blocks]
    steps = torch.stack([g1.step(seq[:, t], t, caches) for t in range(65)], dim=1)
    diff = float((full - steps).abs().max().detach())
    print(f"[smoke] kv-cache max diff {diff:.2e}")
    assert diff < 1e-4
    toks = ev_test.sample_tokens(g1, 64, 1, "cpu")
    toks_gpu = ev_test.sample_tokens(g1, 64, 1, "cuda") if torch.cuda.is_available() else toks
    print(f"[smoke] cpu/gpu sampled rows identical: {(toks == toks_gpu).all(1).sum()}/64; example {ev_test.tokens_to_fen(toks[0])}")
    assert ev_train.SAMPLE_SEED != ev_test.SAMPLE_SEED

    # 4. full corpus load (verifies pinned hashes) and timing.
    t0 = time.time()
    corpus = ev_test.load_lichess_corpus(ROOT)
    print(f"[smoke] corpus rows={corpus[0].shape[0]} in {time.time() - t0:.0f}s")
    q = ev_test.tokens_to_codes(toks[:2])
    t0 = time.time()
    d = ev_test.nearest_distance(corpus[0], corpus[1], q[0][0], int(q[1][0]))
    print(f"[smoke] one corpus NN query: d={d} in {time.time() - t0:.2f}s")
    # a Lichess board must be at distance 0 from the corpus
    lb, ls = ev_test.puzzle_board(batch.column(0)[7].as_py(), batch.column(1)[7].as_py())
    codes = ev_test._CHAR_CODE[np.frombuffer(lb.encode(), dtype=np.uint8)][None]
    assert ev_test.nearest_distance(corpus[0], corpus[1], ev_test.pack_codes(codes)[0], ls) == 0
    # GPU novelty index returns exactly the CPU distances (incl. small ones).
    idx_cpu = ev_test.NoveltyIndex(*corpus, "cpu")
    idx_dev = ev_test.NoveltyIndex(*corpus, "cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(0)
    qs = []
    for r in rng.choice(corpus[0].shape[0], 6, replace=False):
        c = corpus[2][r].copy()
        pos = rng.choice(64, int(rng.integers(0, 5)), replace=False)
        c[pos] = (c[pos] + 1) % 13
        qs.append((c, int(corpus[1][r])))
    for j in range(2):
        qs.append(((toks[j, :64].astype(np.int16) - 1).astype(np.uint8), int(toks[j, 64] == ev_test.BLACK_TOKEN)))
    t0 = time.time()
    got = [idx_dev.nearest(c, ev_test.pack_codes(c[None])[0], s) for c, s in qs]
    t_dev = time.time() - t0
    want = [idx_cpu.nearest(c, ev_test.pack_codes(c[None])[0], s) for c, s in qs]
    print(f"[smoke] novelty index gpu={idx_dev.gpu is not None} distances {got} ({t_dev:.2f}s) cpu {want}")
    assert got == want
    print("[smoke] OK")


if __name__ == "__main__":
    main()

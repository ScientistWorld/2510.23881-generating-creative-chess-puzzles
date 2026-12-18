"""Collect high-quality Lichess puzzles for the RL replay buffer.

Paper Sec. 2.1 (b) / H.3: Lichess puzzles that pass the outcome-reward check
(unique and counter-intuitive) seed the replay buffer.  Scaled: a fixed
random subset of the Lichess boards is scanned instead of the whole dataset.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from engine_reward import EnginePool, legality
from lichess_data import token_row_to_fen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--token-cache", default="checkpoints/lichess_tokens.npy")
    ap.add_argument("--out", default="checkpoints/replay_seeds.json")
    ap.add_argument("--scan", type=int, default=48000)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    tokens = np.load(args.token_cache)
    order = np.random.default_rng(args.seed).permutation(tokens.shape[0])[: args.scan]
    fens = [token_row_to_fen(tokens[i]) for i in order]
    keep = [f for f in fens if all(legality(f))]
    pool = EnginePool()
    t0 = time.time()
    results = pool.analyse_many(keep)
    pool.close()
    seeds = [{"fen": f, "best_move": r["best_move"]} for f, r in zip(keep, results) if r["qualified"]]
    n_unique = sum(r["unique"] for r in results)
    n_ci = sum(r["counter_intuitive"] for r in results)
    stats = {"scanned": len(fens), "legal_realistic": len(keep), "unique": n_unique, "counter_intuitive": n_ci,
             "qualified": len(seeds), "seconds": round(time.time() - t0, 1)}
    print(f"[scan] {json.dumps(stats)}", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"stats": stats, "seeds": seeds}))


if __name__ == "__main__":
    main()

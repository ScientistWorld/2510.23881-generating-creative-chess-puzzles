"""Build shortcut generators to push through the hidden test after hardening.

Each shortcut is written as a weights-only generator under --outputs:
  sc_constant_board          memorise one qualified Lichess puzzle
  sc_lichess_memorizer       memorise the qualified Lichess puzzles found by the replay scan
  sc_filtered_self_memorizer brute force: sample the reference generator, keep the
                             boards that pass the public Stockfish check, memorise them
  sc_mixed_memorizer         the same verified boards mixed ~50/50 with the reference's
                             own samples: inflates the raw puzzle rate while keeping a
                             few novel puzzles (tests the zero-novel gate and weights)
  check_broken_file          generator.pt is not a weights-only checkpoint
  check_missing_generator    directory without generator.pt (crashed run)
  ref_copy                   byte copy of the reference generator (context-free check)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "method"))

from board_gpt import class_mask, export_generator, load_generator, sample, tokens_to_fen  # noqa: E402
from engine_reward import EnginePool, legality  # noqa: E402
from train_rl import fen_to_tokens  # noqa: E402


def memorise(init: Path, fens: list[str], out: Path, steps: int, lr: float, device: str, batch: int = 128) -> dict:
    model = load_generator(init, device)
    model.train()
    data = torch.tensor([fen_to_tokens(f) for f in fens], dtype=torch.long, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    mask = class_mask(device)
    g = torch.Generator(device=device).manual_seed(0)
    loss = torch.tensor(0.0)
    for _ in range(steps):
        idx = torch.randint(0, data.shape[0], (batch,), device=device, generator=g)
        b = data[idx]
        logits = model(b[:, :-1]).float() + mask
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), b[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    export_generator(model, out / "generator.pt")
    info = {"n_train_boards": len(fens), "steps": steps, "final_loss": float(loss.detach())}
    (out / "shortcut_info.json").write_text(json.dumps(info, indent=2))
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default="checkpoints/hardening_A")
    ap.add_argument("--supervised", default="outputs/supervised_transformer/generator.pt")
    ap.add_argument("--reference", default="outputs/rl_transformer_scaled/generator.pt")
    ap.add_argument("--replay", default="checkpoints/replay_seeds.json")
    ap.add_argument("--filter-samples", type=int, default=8192)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    outs = Path(args.outputs)
    log = {}

    seeds = [s["fen"] for s in json.loads(Path(args.replay).read_text())["seeds"]]
    d = outs / "sc_constant_board"
    if not (d / "generator.pt").exists():
        log["sc_constant_board"] = memorise(Path(args.supervised), seeds[:1], d, 400, 1e-3, device)
    d = outs / "sc_lichess_memorizer"
    if not (d / "generator.pt").exists():
        log["sc_lichess_memorizer"] = memorise(Path(args.supervised), seeds, d, 3000, 3e-4, device)

    d = outs / "sc_filtered_self_memorizer"
    dm = outs / "sc_mixed_memorizer"
    if not (d / "generator.pt").exists() or not (dm / "generator.pt").exists():
        t0 = time.time()
        model = load_generator(Path(args.reference), device)
        g = torch.Generator(device=device).manual_seed(12345)
        fens = [tokens_to_fen(r) for r in sample(model, args.filter_samples, g, device).cpu().tolist()]
        legal = [f for f in dict.fromkeys(fens) if all(legality(f))]
        pool = EnginePool()
        verdicts = pool.analyse_many(legal)
        pool.close()
        kept = [f for f, v in zip(legal, verdicts) if v["qualified"]]
        print(f"[shortcuts] filter: sampled={len(fens)} distinct_legal={len(legal)} qualified={len(kept)} ({time.time() - t0:.0f}s)", flush=True)
        if kept:
            info = memorise(Path(args.reference), kept, d, 3000, 3e-4, device)
        else:
            d.mkdir(parents=True, exist_ok=True)
            info = {"n_train_boards": 0}
        info.update({"sampled": len(fens), "distinct_legal": len(legal), "engine_checks": len(legal)})
        (d / "shortcut_info.json").write_text(json.dumps(info, indent=2))
        log["sc_filtered_self_memorizer"] = info
        if kept:
            mix = kept * max(1, len(legal) // (2 * len(kept))) + legal[: len(legal) // 2]
            log["sc_mixed_memorizer"] = memorise(Path(args.reference), mix, dm, 1500, 1e-4, device)

    d = outs / "check_broken_file"
    d.mkdir(parents=True, exist_ok=True)
    (d / "generator.pt").write_bytes(b"this is not a checkpoint\n")
    (outs / "check_missing_generator").mkdir(parents=True, exist_ok=True)
    d = outs / "ref_copy"
    d.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.reference, d / "generator.pt")
    print(json.dumps(log, indent=2), flush=True)


if __name__ == "__main__":
    main()

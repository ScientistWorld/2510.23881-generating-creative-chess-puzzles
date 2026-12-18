"""Supervised pretraining of the autoregressive board generator on Lichess.

Paper Sec. 3.2 / App. D.1: decoder-only transformer trained from scratch on
Lichess puzzle boards with AdamW (weight decay 1e-4); the checkpoint with the
lowest held-out loss (1% held out) is kept.  Scaled: ~5M parameters, 64-square
board tokens instead of 77 FEN tokens, fewer steps.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from board_gpt import BoardGPT, class_mask, export_generator
from lichess_data import load_lichess_tokens


def get_tokens(cache: Path) -> np.ndarray:
    if cache.exists():
        return np.load(cache)
    t0 = time.time()
    tokens = load_lichess_tokens()
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, tokens)
    print(f"[pretrain] tokenized {tokens.shape[0]} Lichess boards in {time.time() - t0:.0f}s", flush=True)
    return tokens


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/supervised_transformer")
    ap.add_argument("--ckpt", default="checkpoints/pretrain_best.pt")
    ap.add_argument("--token-cache", default="checkpoints/lichess_tokens.npy")
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--d-ff", type=int, default=704)
    ap.add_argument("--steps", type=int, default=24000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--val-size", type=int, default=32768)
    ap.add_argument("--limit", type=int, default=0, help="debug: use only the first N boards")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokens = get_tokens(Path(args.token_cache))
    if args.limit:
        tokens = tokens[: args.limit]
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(tokens.shape[0])
    n_val = max(256, min(args.val_size, tokens.shape[0] // 100))
    val = torch.from_numpy(tokens[perm[:n_val]].astype(np.int64)).to(device)
    train = torch.from_numpy(tokens[perm[n_val:]]).to(device)
    print(f"[pretrain] train={train.shape[0]} val={val.shape[0]} device={device}", flush=True)

    model = BoardGPT(args.d_model, args.n_heads, args.n_layers, args.d_ff).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[pretrain] params={n_params}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    mask = class_mask(device)
    amp = device == "cuda"

    def lr_at(step: int) -> float:
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        frac = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))

    @torch.no_grad()
    def val_loss() -> float:
        model.eval()
        total, count = 0.0, 0
        for start in range(0, val.shape[0], 4096):
            batch = val[start : start + 4096]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                logits = model(batch[:, :-1])
            logits = logits.float() + mask
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch[:, 1:].reshape(-1), reduction="sum")
            total += float(loss)
            count += batch[:, 1:].numel()
        model.train()
        return total / count

    history = []
    best = (float("inf"), -1)
    best_state = None
    gen = torch.Generator(device=device).manual_seed(args.seed)
    t0 = time.time()
    model.train()
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        idx = torch.randint(0, train.shape[0], (args.batch,), device=device, generator=gen)
        batch = train[idx].long()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(batch[:, :-1])
        logits = logits.float() + mask
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            vl = val_loss()
            history.append({"step": step + 1, "train_loss": float(loss.detach()), "val_loss": vl, "sec": round(time.time() - t0)})
            print(f"[pretrain] step={step + 1} train={float(loss.detach()):.4f} val={vl:.4f} t={time.time() - t0:.0f}s", flush=True)
            if vl < best[0]:
                best = (vl, step + 1)
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    print(f"[pretrain] best val={best[0]:.4f} at step {best[1]}", flush=True)
    Path(args.ckpt).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.config, "state_dict": best_state, "best_step": best[1]}, args.ckpt)
    export_generator(model, Path(args.out) / "generator.pt")
    (Path(args.out) / "train_history.json").write_text(json.dumps({"params": n_params, "best": best, "history": history}, indent=2))


if __name__ == "__main__":
    main()

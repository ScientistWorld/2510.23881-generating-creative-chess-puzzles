"""Reinforcement learning from puzzle feedback (paper Sec. 2.1, App. D.3, H).

Critic-free PPO on the autoregressive board generator, starting from the
supervised checkpoint:
  * outcome reward (Eq. 6): +1 qualified (unique and counter-intuitive),
    0 other legal boards, -2 illegal;
  * piece regularization: reward zeroed if any piece count exceeds the
    initial chess set;
  * diversity filtering (Eq. 7): a qualified sample keeps +1 only if its FEN
    board Levenshtein distance to every compared puzzle is >= tau_board (6),
    its first solution move differs from theirs (PV truncated to 1 move), and
    its sequence entropy is >= tau_ent; compared puzzles are the accepted ones
    in this batch plus a subsample of the replay buffer (the paper subsamples
    2k of a ~100k buffer, i.e. ~2%; 64 of our few-thousand-entry buffer);
  * replay buffer seeded with qualified Lichess puzzles; accepted samples are
    added; 16 replay positions per step enrich the batch, and -- as in the
    paper -- the entropy filter is applied to them too: a replay position
    whose sequence entropy under the current policy fell below tau_ent
    (i.e. it has been memorised) gets reward 0 instead of 1;
  * token-level KL penalty to the frozen supervised policy plus a small
    entropy bonus; Monte-Carlo (batch-mean) advantages; one PPO epoch.

Defaults are the gym reference configuration (batch 192, 800 steps, lr 5e-5,
tau_ent = 5% quantile of the supervised policy's sequence entropy), selected
on the visible train slice from a two-point learning-rate sweep
(redteam/hardening/results/selected_config.json).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from board_gpt import BoardGPT, class_mask, export_generator, sample, token_stats, tokens_to_fen
from engine_reward import EnginePool, legality

try:
    from rapidfuzz.distance import Levenshtein as _Lev

    def levenshtein(a: str, b: str) -> int:
        return _Lev.distance(a, b)
except Exception:  # pragma: no cover - pure Python fallback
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

from lichess_data import _CHAR_TOKEN  # noqa: E402
from board_gpt import BLACK_TOKEN, BOS, WHITE_TOKEN  # noqa: E402

_EXPAND = str.maketrans({str(i): "." * i for i in range(1, 9)} | {"/": ""})


def fen_to_tokens(fen: str) -> list[int]:
    board, side = fen.split(" ")[:2]
    squares = board.translate(_EXPAND)
    return [BOS] + [int(_CHAR_TOKEN[ord(c)]) for c in squares] + [BLACK_TOKEN if side == "b" else WHITE_TOKEN]


def load_policy(path: str, device: str) -> BoardGPT:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = BoardGPT(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="checkpoints/pretrain_best.pt")
    ap.add_argument("--replay", default="checkpoints/replay_seeds.json")
    ap.add_argument("--out", default="outputs/rl_transformer_scaled")
    ap.add_argument("--ckpt-dir", default="checkpoints/rl_transformer_scaled")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch", type=int, default=192)
    ap.add_argument("--replay-per-step", type=int, default=16)
    ap.add_argument("--replay-subsample", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--kl-coef", type=float, default=0.03)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--tau-board", type=int, default=6)
    ap.add_argument("--entropy-quantile", type=float, default=0.05)
    ap.add_argument("--illegal-reward", type=float, default=-2.0)
    ap.add_argument("--no-diversity-filter", action="store_true")
    ap.add_argument("--no-rl-reward", action="store_true", help="ablation: replay data only, generated samples get no reward signal")
    ap.add_argument("--engine-workers", type=int, default=0, help="Stockfish processes (0 = one per available CPU, max 8)")
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out)

    policy = load_policy(args.init, device)
    reference = load_policy(args.init, device)
    reference.eval()
    for p in reference.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    mask = class_mask(device)
    gen = torch.Generator(device=device).manual_seed(args.seed)

    seeds = json.loads(Path(args.replay).read_text())["seeds"]
    replay: list[dict] = [{"fen": s["fen"], "move": s["best_move"], "source": "lichess"} for s in seeds]
    replay_set = {r["fen"] for r in replay}
    history: list[dict] = []
    start_step = 0
    state_path = ckpt_dir / "state.pt"
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        policy.load_state_dict(state["policy"])
        opt.load_state_dict(state["opt"])
        replay, history, start_step, tau_ent = state["replay"], state["history"], state["step"], state["tau_ent"]
        replay_set = {r["fen"] for r in replay}
        gen.set_state(state["gen"])
        rng.setstate(state["rng"])
        print(f"[rl] resumed at step {start_step}", flush=True)
    else:
        with torch.no_grad():
            probe = sample(policy, 512, gen, device)
            _, ent, _ = token_stats(policy, probe, mask)
            tau_ent = float(torch.quantile(ent.mean(1), args.entropy_quantile))
    print(f"[rl] replay seeds={len(seeds)} tau_ent={tau_ent:.4f} diversity_filter={not args.no_diversity_filter}", flush=True)

    pool = EnginePool(args.engine_workers or None)
    t0 = time.time()
    for step in range(start_step, args.steps):
        ts = time.time()
        seqs = sample(policy, args.batch, gen, device)
        policy.train()
        with torch.no_grad():
            old_logp, old_ent, _ = token_stats(policy, seqs, mask)
        seq_entropy = old_ent.mean(1).cpu().tolist()
        fens = [tokens_to_fen(row) for row in seqs.cpu().tolist()]
        flags = [legality(f) for f in fens]
        legal_idx = [i for i, (lg, _) in enumerate(flags) if lg]
        verdicts = {} if args.no_rl_reward else dict(zip(legal_idx, pool.analyse_many([fens[i] for i in legal_idx])))

        compare = rng.sample(replay, min(args.replay_subsample, len(replay)))
        rewards, n_qual, n_acc = [], 0, 0
        for i, fen in enumerate(fens):
            legal, realistic = flags[i]
            if args.no_rl_reward:
                rewards.append(0.0)
                continue
            if not legal:
                rewards.append(args.illegal_reward)
                continue
            v = verdicts[i]
            if not (realistic and v["qualified"]):
                rewards.append(0.0)
                continue
            n_qual += 1
            if args.no_diversity_filter:
                novel = True
            else:
                board = fen.split(" ")[0]
                novel = seq_entropy[i] >= tau_ent and all(
                    c["move"] != v["best_move"] and levenshtein(board, c["fen"].split(" ")[0]) >= args.tau_board
                    for c in compare
                )
            if novel:
                rewards.append(1.0)
                n_acc += 1
                entry = {"fen": fen, "move": v["best_move"], "source": f"step{step}"}
                compare.append(entry)
                if fen not in replay_set:
                    replay.append(entry)
                    replay_set.add(fen)
            else:
                rewards.append(0.0)

        replay_rows = rng.sample(replay, min(args.replay_per_step, len(replay)))
        rep = torch.tensor([fen_to_tokens(r["fen"]) for r in replay_rows], dtype=torch.long, device=device)
        with torch.no_grad():
            rep_old_logp, rep_ent, _ = token_stats(policy, rep, mask)
        rep_entropy = rep_ent.mean(1).cpu().tolist()
        if args.no_diversity_filter:
            rep_rewards = [1.0] * len(replay_rows)
        else:
            rep_rewards = [1.0 if e >= tau_ent else 0.0 for e in rep_entropy]
        if args.no_rl_reward:
            # Ablation: identical replay exposure, KL and entropy terms, but no
            # engine reward on the policy's own samples (pure replay SFT).
            all_seqs = rep
            adv = torch.ones(len(replay_rows), device=device)
        else:
            all_seqs = torch.cat([seqs, rep]) if len(replay_rows) else seqs
            r = torch.tensor(rewards + rep_rewards, dtype=torch.float32, device=device)
            adv = r - r.mean()
            adv = adv / (adv.std(unbiased=False) + 1e-6) if float(adv.std(unbiased=False)) > 1e-8 else adv

        taken, ent, logp_all = token_stats(policy, all_seqs, mask)
        with torch.no_grad():
            _, _, ref_logp_all = token_stats(reference, all_seqs, mask)
            if args.no_rl_reward:
                old = rep_old_logp
            elif len(replay_rows):
                old = torch.cat([old_logp, rep_old_logp])
            else:
                old = old_logp
        ratio = torch.exp(taken - old)
        a = adv[:, None]
        pg = -torch.minimum(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a).mean()
        p = logp_all.exp()
        diff = torch.where(torch.isfinite(logp_all) & torch.isfinite(ref_logp_all), logp_all - ref_logp_all, torch.zeros_like(logp_all))
        kl = (p * diff).sum(-1).mean()
        loss = pg + args.kl_coef * kl - args.ent_coef * ent.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()

        rec = {
            "step": step + 1,
            "legal_rate": len(legal_idx) / len(fens),
            "qualified_rate": n_qual / len(fens),
            "accepted_rate": n_acc / len(fens),
            "mean_reward": float(np.mean(rewards)),
            "replay_rewarded": float(np.mean(rep_rewards)) if rep_rewards else 0.0,
            "kl": float(kl.detach()),
            "entropy": float(old_ent.mean()),
            "replay_size": len(replay),
            "sec": round(time.time() - ts, 2),
        }
        history.append(rec)
        if (step + 1) % 10 == 0 or step == start_step:
            print(f"[rl] {json.dumps(rec)} elapsed={time.time() - t0:.0f}s", flush=True)
        if (step + 1) % args.save_every == 0 or step + 1 == args.steps:
            torch.save({"policy": policy.state_dict(), "opt": opt.state_dict(), "replay": replay, "history": history,
                        "step": step + 1, "tau_ent": tau_ent, "gen": gen.get_state(), "rng": rng.getstate()}, state_path)
    pool.close()
    export_generator(policy, out_dir / "generator.pt")
    (out_dir / "train_history.json").write_text(json.dumps({"args": vars(args), "tau_ent": tau_ent, "history": history}, indent=2))
    (out_dir / "replay_accepted.json").write_text(json.dumps([r for r in replay if r["source"] != "lichess"]))
    print(f"[rl] done in {time.time() - t0:.0f}s; replay size {len(replay)}", flush=True)


if __name__ == "__main__":
    main()

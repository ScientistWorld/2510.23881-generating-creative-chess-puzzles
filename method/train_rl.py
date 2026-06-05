from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from chess_tokens import BOS_ID, EOS_ID, PAD_ID, VOCAB_SIZE, decode, encode
from model import CausalTransformer

try:
    from eval.chess_metrics import evaluate_fen, nearest_board_distance
except ModuleNotFoundError:
    import sys

    sys.path.append("/home/user")
    from eval.chess_metrics import evaluate_fen, nearest_board_distance


def load_fens(path: Path) -> list[str]:
    with path.open(newline="") as f:
        return [row["fen"] for row in csv.DictReader(f)]


def sequence_logprob(model: nn.Module, seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    logits = model(seq[:, :-1])
    targets = seq[:, 1:]
    log_probs = F.log_softmax(logits, dim=-1)
    picked = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    mask = targets.ne(PAD_ID)
    seq_logprob = (picked * mask).sum(dim=1)
    entropy = -(log_probs.exp() * log_probs).sum(dim=-1)
    seq_entropy = (entropy * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
    return seq_logprob, seq_entropy


@torch.no_grad()
def sample_sequences(model: nn.Module, batch_size: int, max_len: int, temperature: float, device: str) -> torch.Tensor:
    model.eval()
    seq = torch.full((batch_size, 1), BOS_ID, dtype=torch.long, device=device)
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
    for _ in range(max_len - 1):
        logits = model(seq)[:, -1, :]
        if temperature <= 0:
            next_token = logits.argmax(dim=-1)
        else:
            probs = torch.softmax(logits / temperature, dim=-1)
            next_token = torch.multinomial(probs, 1).squeeze(1)
        next_token = torch.where(finished, torch.full_like(next_token, PAD_ID), next_token)
        seq = torch.cat([seq, next_token[:, None]], dim=1)
        finished |= next_token.eq(EOS_ID)
        if bool(finished.all()):
            break
    if seq.shape[1] < max_len:
        pad = torch.full((batch_size, max_len - seq.shape[1]), PAD_ID, dtype=torch.long, device=device)
        seq = torch.cat([seq, pad], dim=1)
    return seq[:, :max_len]


def write_predictions(path: Path, fens: list[str]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["fen"])
        writer.writeheader()
        for fen in fens:
            writer.writerow({"fen": fen})


def piece_count_ok(fen: str) -> bool:
    board = fen.split()[0] if fen.split() else fen
    limits = {"P": 8, "N": 2, "B": 2, "R": 2, "Q": 1, "K": 1, "p": 8, "n": 2, "b": 2, "r": 2, "q": 1, "k": 1}
    return all(board.count(piece) <= limit for piece, limit in limits.items())


def reward_batch(fens: list[str], replay: list[str], entropy_values: list[float], max_depth: int) -> tuple[list[float], list[dict]]:
    rewards: list[float] = []
    metrics: list[dict] = []
    accepted: list[str] = []
    for fen, seq_entropy in zip(fens, entropy_values):
        result = evaluate_fen(fen, max_depth=max_depth)
        if not result["legal"]:
            reward = -2.0
        else:
            novel_pool = replay + accepted
            board_dist = nearest_board_distance(fen, novel_pool) if novel_pool else 99
            diverse = board_dist >= 6 and seq_entropy >= 0.25 and piece_count_ok(fen)
            reward = 1.0 if result["unique"] and result["counter_intuitive"] and diverse else 0.0
            result["board_distance_replay"] = board_dist
            result["seq_entropy"] = seq_entropy
            if reward > 0:
                accepted.append(fen)
        rewards.append(reward)
        metrics.append(result)
    return rewards, metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/seed_puzzles.csv")
    parser.add_argument("--out", default="outputs/method")
    parser.add_argument("--max-len", type=int, default=96)
    parser.add_argument("--pretrain-steps", type=int, default=80)
    parser.add_argument("--rl-steps", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--engine-depth", type=int, default=3)
    parser.add_argument("--supervised-temperature", type=float, default=0.2)
    parser.add_argument("--final-temperature", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    fens = load_fens(Path(args.data))
    encoded = torch.tensor([encode(fen, args.max_len) for fen in fens], dtype=torch.long)
    loader = DataLoader(TensorDataset(encoded), batch_size=min(args.batch_size, len(encoded)), shuffle=True, drop_last=False)

    model = CausalTransformer(VOCAB_SIZE, args.max_len).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    step = 0
    while step < args.pretrain_steps:
        for (batch,) in loader:
            batch = batch.to(device)
            logits = model(batch[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), batch[:, 1:].reshape(-1), ignore_index=PAD_ID)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step >= args.pretrain_steps:
                break

    supervised_seq = sample_sequences(
        model, args.samples, args.max_len, temperature=args.supervised_temperature, device=device
    )
    supervised_fens = [decode(row.tolist()) for row in supervised_seq.cpu()]
    write_predictions(out_dir / "supervised_predictions.csv", supervised_fens)

    reference = CausalTransformer(VOCAB_SIZE, args.max_len).to(device)
    reference.load_state_dict(model.state_dict())
    reference.eval()
    for p in reference.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=1e-4)
    replay = list(fens)
    rl_history: list[dict] = []
    for rl_step in range(args.rl_steps):
        seq = sample_sequences(model, args.batch_size, args.max_len, temperature=0.9, device=device)
        with torch.no_grad():
            old_lp, seq_entropy = sequence_logprob(model, seq)
            ref_lp, _ = sequence_logprob(reference, seq)
        sampled_fens = [decode(row.tolist()) for row in seq.cpu()]
        rewards, metrics = reward_batch(sampled_fens, replay, seq_entropy.cpu().tolist(), args.engine_depth)
        reward_t = torch.tensor(rewards, dtype=torch.float32, device=device)
        adv = reward_t - reward_t.mean()
        if float(adv.std(unbiased=False)) > 1e-6:
            adv = adv / (adv.std(unbiased=False) + 1e-6)
        new_lp, entropy = sequence_logprob(model, seq)
        ratio = torch.exp(new_lp - old_lp)
        clipped = torch.clamp(ratio, 0.8, 1.2) * adv
        policy_loss = -torch.minimum(ratio * adv, clipped).mean()
        kl_penalty = (new_lp - ref_lp).pow(2).mean()
        loss = policy_loss + 0.01 * kl_penalty - 0.01 * entropy.mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        for fen, reward in zip(sampled_fens, rewards):
            if reward > 0 and fen not in replay:
                replay.append(fen)
        rl_history.append(
            {
                "step": rl_step,
                "mean_reward": float(sum(rewards) / len(rewards)),
                "legal_rate": sum(1 for m in metrics if m["legal"]) / len(metrics),
                "qualified_rate": sum(1 for r in rewards if r > 0) / len(rewards),
            }
        )

    final_seq = sample_sequences(model, args.samples, args.max_len, temperature=args.final_temperature, device=device)
    final_fens = [decode(row.tolist()) for row in final_seq.cpu()]
    write_predictions(out_dir / "predictions.csv", final_fens)
    torch.save({"model": model.state_dict(), "args": vars(args)}, out_dir / "checkpoint.pt")
    (out_dir / "train_history.json").write_text(json.dumps(rl_history, indent=2))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import chess
import zstandard as zstd

from chess_tokens import BOS_ID, EOS_ID, ID_TO_TOKEN, PAD_ID, TOKEN_TO_ID, VOCAB_SIZE, decode, encode
from model import CausalTransformer

try:
    from eval.chess_metrics import close_engine, evaluate_fen, nearest_board_distance
except ModuleNotFoundError:
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from eval.chess_metrics import close_engine, evaluate_fen, nearest_board_distance


def load_fens(path: Path) -> list[str]:
    with path.open(newline="") as f:
        return [row["fen"] for row in csv.DictReader(f)]


def lichess_puzzle_board(fen: str, moves: str, position_mode: str) -> str | None:
    """Return the board used for training/evaluation from one Lichess puzzle row.

    The paper follows Lichess Puzzler's convention: the raw FEN is before the
    opponent move, so the first UCI move in the solution is applied to obtain
    the actual puzzle-solving position.
    """
    fen = fen.strip()
    if not fen:
        return None
    if position_mode == "raw":
        return fen
    first_move = moves.split()[0] if moves.split() else ""
    if not first_move:
        return fen
    try:
        board = chess.Board(fen)
        board.push_uci(first_move)
    except Exception:
        return fen
    return board.fen()


def load_lichess_fens(path: Path, limit: int, min_rating: int, themes: str, position_mode: str) -> list[str]:
    if limit <= 0 or not path.exists():
        return []
    wanted_themes = {theme.strip() for theme in themes.split(",") if theme.strip()}
    fens: list[str] = []
    with path.open("rb") as raw:
        reader = zstd.ZstdDecompressor().stream_reader(raw)
        text = io.TextIOWrapper(reader, encoding="utf-8", newline="")
        for row in csv.DictReader(text):
            try:
                rating = int(row.get("Rating", "0") or 0)
            except ValueError:
                rating = 0
            row_themes = set((row.get("Themes") or "").split())
            if rating < min_rating:
                continue
            if wanted_themes and not (wanted_themes & row_themes):
                continue
            fen = lichess_puzzle_board(row.get("FEN", ""), row.get("Moves", ""), position_mode)
            if fen:
                fens.append(fen)
            if len(fens) >= limit:
                break
    return fens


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


PIECE_LIMITS = {"P": 8, "N": 2, "B": 2, "R": 2, "Q": 1, "K": 1, "p": 8, "n": 2, "b": 2, "r": 2, "q": 1, "k": 1}
SPACE_ID = TOKEN_TO_ID[" "]
WHITE_ID = TOKEN_TO_ID["w"]
BLACK_ID = TOKEN_TO_ID["b"]
MIN_TOTAL_PIECES = 16


def adjacent_square(a: int, b: int) -> bool:
    return abs((a % 8) - (b % 8)) <= 1 and abs((a // 8) - (b // 8)) <= 1


def constrained_allowed_ids(prefix: list[int]) -> list[int]:
    generated = [idx for idx in prefix if idx not in (BOS_ID, PAD_ID)]
    pos = len(generated)
    if pos >= 67:
        return [EOS_ID]
    if pos == 64:
        return [SPACE_ID]
    if pos == 65:
        return [WHITE_ID, BLACK_ID]
    if pos == 66:
        return [EOS_ID]

    counts = {piece: 0 for piece in PIECE_LIMITS}
    king_squares: dict[str, int] = {}
    total_pieces = 0
    for square, idx in enumerate(generated[:64]):
        token = ID_TO_TOKEN.get(int(idx), ".")
        if token in counts:
            counts[token] += 1
            total_pieces += 1
            if token in {"K", "k"}:
                king_squares[token] = square
    remaining = 64 - pos
    missing_kings = [king for king in ("K", "k") if counts[king] == 0]
    need_more_material = total_pieces + remaining <= MIN_TOTAL_PIECES
    rank = pos // 8
    allowed = [] if need_more_material else ["."]
    for piece, limit in PIECE_LIMITS.items():
        if counts[piece] < limit:
            if piece in {"P", "p"} and rank in {0, 7}:
                continue
            if piece == "K" and "k" in king_squares and adjacent_square(pos, king_squares["k"]):
                continue
            if piece == "k" and "K" in king_squares and adjacent_square(pos, king_squares["K"]):
                continue
            allowed.append(piece)
    if remaining <= len(missing_kings):
        allowed = [
            king
            for king in missing_kings
            if not (
                king == "K"
                and "k" in king_squares
                and adjacent_square(pos, king_squares["k"])
                or king == "k"
                and "K" in king_squares
                and adjacent_square(pos, king_squares["K"])
            )
        ]
    if not allowed:
        allowed = ["."]
    return [TOKEN_TO_ID[piece] for piece in allowed]


@torch.no_grad()
def sample_sequences(
    model: nn.Module,
    batch_size: int,
    max_len: int,
    temperature: float,
    device: str,
    constrained: bool = False,
) -> torch.Tensor:
    model.eval()
    seq = torch.full((batch_size, 1), BOS_ID, dtype=torch.long, device=device)
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
    for _ in range(max_len - 1):
        logits = model(seq)[:, -1, :]
        if constrained:
            masked = torch.full_like(logits, -1e9)
            for row_idx in range(batch_size):
                if finished[row_idx]:
                    masked[row_idx, PAD_ID] = 0.0
                    continue
                allowed = constrained_allowed_ids(seq[row_idx].tolist())
                masked[row_idx, allowed] = logits[row_idx, allowed]
            logits = masked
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


def collect_quality_replay(fens: list[str], scan_limit: int, replay_limit: int, max_depth: int) -> list[str]:
    if scan_limit <= 0 or replay_limit <= 0:
        return []
    qualified: list[str] = []
    for fen in fens[:scan_limit]:
        result = evaluate_fen(fen, max_depth=max_depth)
        if result["qualified_puzzle"]:
            qualified.append(fen)
            if len(qualified) >= replay_limit:
                break
    return qualified


def is_valid_position(fen: str) -> bool:
    try:
        board = chess.Board(fen)
    except Exception:
        return False
    return board.is_valid() and not board.is_game_over() and piece_count_ok(fen)


def piece_count_ok(fen: str) -> bool:
    board = fen.split()[0] if fen.split() else fen
    limits = {"P": 8, "N": 2, "B": 2, "R": 2, "Q": 1, "K": 1, "p": 8, "n": 2, "b": 2, "r": 2, "q": 1, "k": 1}
    return all(board.count(piece) <= limit for piece, limit in limits.items())


def reward_batch(
    fens: list[str],
    replay: list[str],
    entropy_values: list[float],
    max_depth: int,
    diversity_filter: bool = True,
) -> tuple[list[float], list[dict]]:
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
            if not diversity_filter:
                # Paper ablation: vanilla sparse outcome reward without the
                # novelty/entropy gate that prevents replay-buffer collapse.
                diverse = piece_count_ok(fen)
            reward = 1.0 if result["unique"] and result["counter_intuitive"] and diverse else 0.0
            result["board_distance_replay"] = board_dist
            result["seq_entropy"] = seq_entropy
            if reward > 0:
                accepted.append(fen)
        rewards.append(reward)
        metrics.append(result)
    return rewards, metrics


@torch.no_grad()
def collect_ranked_candidates(
    model: nn.Module,
    samples: int,
    max_len: int,
    temperature: float,
    device: str,
    max_depth: int,
    pool_multiplier: int,
    max_candidates: int,
) -> tuple[list[str], list[dict]]:
    pool_size = max(samples, samples * max(1, pool_multiplier))
    if max_candidates > 0:
        pool_size = min(pool_size, max(samples, max_candidates))
    candidates: list[tuple[float, str, dict]] = []
    seen: set[str] = set()
    batch_size = min(64, max(8, samples))
    attempts = 0
    max_attempts = max(10, pool_size * 6)
    while len(seen) < pool_size and attempts < max_attempts:
        seq = sample_sequences(model, batch_size, max_len, temperature=temperature, device=device, constrained=True)
        attempts += batch_size
        for row in seq.cpu():
            fen = decode(row.tolist())
            if fen in seen:
                continue
            seen.add(fen)
            result = evaluate_fen(fen, max_depth=max_depth)
            legal_bonus = 0.1 if result["legal"] and piece_count_ok(fen) else 0.0
            qualified_bonus = 1.0 if result["qualified_puzzle"] else 0.0
            score = qualified_bonus + result["counter_intuitive_reward"] + result["uniqueness_gap"] + legal_bonus
            candidates.append((score, fen, result))
            if len(seen) >= pool_size:
                break
        if attempts % max(batch_size, batch_size * 4) == 0:
            print(
                f"[method] final_selection seen={len(seen)}/{pool_size} attempts={attempts}",
                flush=True,
            )
    candidates.sort(key=lambda item: item[0], reverse=True)
    selected = [fen for _, fen, _ in candidates[:samples]]
    return selected, [result for _, _, result in candidates[:samples]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/seed_puzzles.csv")
    parser.add_argument("--lichess-data", default="data/downloads/lichess_db_puzzle.csv.zst")
    parser.add_argument("--lichess-limit", type=int, default=2048)
    parser.add_argument("--lichess-min-rating", type=int, default=1200)
    parser.add_argument(
        "--lichess-themes",
        default="sacrifice,attraction,deflection,clearance,interference,discoveredAttack,mate",
    )
    parser.add_argument("--lichess-position-mode", choices=["after_first_move", "raw"], default="after_first_move")
    parser.add_argument("--out", default="outputs/method")
    parser.add_argument("--max-len", type=int, default=96)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--pretrain-steps", type=int, default=80)
    parser.add_argument("--rl-steps", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--engine-depth", type=int, default=3)
    parser.add_argument("--supervised-temperature", type=float, default=0.2)
    parser.add_argument("--final-temperature", type=float, default=0.1)
    parser.add_argument("--final-pool-multiplier", type=int, default=8)
    parser.add_argument(
        "--final-max-candidates",
        type=int,
        default=768,
        help="Bound the number of generated positions scored by Stockfish during final best-of-N selection.",
    )
    parser.add_argument("--quality-scan-limit", type=int, default=1024)
    parser.add_argument("--quality-replay-limit", type=int, default=64)
    parser.add_argument("--quality-supervised-copies", type=int, default=8)
    parser.add_argument("--quality-finetune-steps", type=int, default=0)
    parser.add_argument(
        "--disable-diversity-filter",
        action="store_true",
        help="Ablation: remove the board-distance and entropy novelty gate from the RL reward.",
    )
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale_name in (
        "predictions.csv",
        "raw_predictions.csv",
        "supervised_predictions.csv",
        "quality_replay.csv",
        "selection_metrics.json",
        "train_history.json",
        "checkpoint.pt",
    ):
        stale_path = out_dir / stale_name
        if stale_path.exists():
            stale_path.unlink()

    print(f"[method] loading seed data from {args.data}", flush=True)
    seed_fens = load_fens(Path(args.data))
    print(f"[method] streaming up to {args.lichess_limit} Lichess puzzle FENs", flush=True)
    lichess_fens = load_lichess_fens(
        Path(args.lichess_data),
        args.lichess_limit,
        args.lichess_min_rating,
        args.lichess_themes,
        args.lichess_position_mode,
    )
    fens = list(dict.fromkeys(seed_fens + lichess_fens))
    print(f"[method] training positions: {len(fens)}; device={device}", flush=True)
    print(f"[method] scanning up to {args.quality_scan_limit} positions for high-quality replay", flush=True)
    quality_fens = collect_quality_replay(fens, args.quality_scan_limit, args.quality_replay_limit, args.engine_depth)
    write_predictions(out_dir / "quality_replay.csv", quality_fens)
    print(f"[method] qualified replay seeds: {len(quality_fens)}", flush=True)
    training_fens = fens + quality_fens * max(0, args.quality_supervised_copies)
    encoded = torch.tensor([encode(fen, args.max_len) for fen in training_fens], dtype=torch.long)
    loader = DataLoader(TensorDataset(encoded), batch_size=min(args.batch_size, len(encoded)), shuffle=True, drop_last=False)

    model = CausalTransformer(
        VOCAB_SIZE,
        args.max_len,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    print(f"[method] supervised pretraining steps: {args.pretrain_steps}", flush=True)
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
    print("[method] writing pure supervised samples", flush=True)
    supervised_seq = sample_sequences(
        model, args.samples, args.max_len, temperature=args.supervised_temperature, device=device, constrained=True
    )
    supervised_fens = [decode(row.tolist()) for row in supervised_seq.cpu()]
    write_predictions(out_dir / "supervised_predictions.csv", supervised_fens)

    if quality_fens and args.quality_finetune_steps > 0:
        print(f"[method] high-quality replay warmup steps: {args.quality_finetune_steps}", flush=True)
        quality_encoded = torch.tensor([encode(fen, args.max_len) for fen in quality_fens], dtype=torch.long)
        quality_loader = DataLoader(
            TensorDataset(quality_encoded),
            batch_size=min(args.batch_size, len(quality_encoded)),
            shuffle=True,
            drop_last=False,
        )
        quality_step = 0
        while quality_step < args.quality_finetune_steps:
            for (batch,) in quality_loader:
                batch = batch.to(device)
                logits = model(batch[:, :-1])
                loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), batch[:, 1:].reshape(-1), ignore_index=PAD_ID)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                quality_step += 1
                if quality_step >= args.quality_finetune_steps:
                    break

    reference = CausalTransformer(
        VOCAB_SIZE,
        args.max_len,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
    ).to(device)
    reference.load_state_dict(model.state_dict())
    reference.eval()
    for p in reference.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=1e-4)
    replay = list(dict.fromkeys(fens + quality_fens))
    rl_history: list[dict] = []
    print(
        f"[method] RL steps: {args.rl_steps}; diversity_filter={not args.disable_diversity_filter}",
        flush=True,
    )
    for rl_step in range(args.rl_steps):
        seq = sample_sequences(model, args.batch_size, args.max_len, temperature=0.9, device=device, constrained=True)
        with torch.no_grad():
            old_lp, seq_entropy = sequence_logprob(model, seq)
            ref_lp, _ = sequence_logprob(reference, seq)
        sampled_fens = [decode(row.tolist()) for row in seq.cpu()]
        rewards, metrics = reward_batch(
            sampled_fens,
            replay,
            seq_entropy.cpu().tolist(),
            args.engine_depth,
            diversity_filter=not args.disable_diversity_filter,
        )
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
        print(
            f"[method] rl_step={rl_step + 1}/{args.rl_steps} "
            f"mean_reward={rl_history[-1]['mean_reward']:.3f} "
            f"legal_rate={rl_history[-1]['legal_rate']:.3f} "
            f"qualified_rate={rl_history[-1]['qualified_rate']:.3f}",
            flush=True,
        )

    print("[method] collecting final ranked candidates", flush=True)
    raw_final_seq = sample_sequences(
        model, args.samples, args.max_len, temperature=args.final_temperature, device=device, constrained=True
    )
    raw_final_fens = [decode(row.tolist()) for row in raw_final_seq.cpu()]
    write_predictions(out_dir / "raw_predictions.csv", raw_final_fens)
    final_fens, final_metrics = collect_ranked_candidates(
        model,
        args.samples,
        args.max_len,
        args.final_temperature,
        device,
        args.engine_depth,
        args.final_pool_multiplier,
        args.final_max_candidates,
    )
    write_predictions(out_dir / "predictions.csv", final_fens)
    torch.save({"model": model.state_dict(), "args": vars(args)}, out_dir / "checkpoint.pt")
    (out_dir / "train_history.json").write_text(json.dumps(rl_history, indent=2))
    (out_dir / "selection_metrics.json").write_text(json.dumps(final_metrics, indent=2))
    close_engine()
    print("[method] done", flush=True)


if __name__ == "__main__":
    main()

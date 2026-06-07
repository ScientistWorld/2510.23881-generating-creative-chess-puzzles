from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from chess_tokens import VOCAB_SIZE
from model import CausalTransformer
from train_rl import close_engine, collect_ranked_candidates, write_predictions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--max-len", type=int, default=96)
    parser.add_argument("--engine-depth", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--pool-multiplier", type=int, default=32)
    parser.add_argument("--max-candidates", type=int, default=2048)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(args.checkpoint, map_location=device)
    saved_args = checkpoint.get("args", {})
    model = CausalTransformer(
        VOCAB_SIZE,
        args.max_len,
        d_model=int(saved_args.get("d_model", 64)),
        n_heads=int(saved_args.get("n_heads", 4)),
        n_layers=int(saved_args.get("n_layers", 2)),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    fens, metrics = collect_ranked_candidates(
        model,
        args.samples,
        args.max_len,
        args.temperature,
        device,
        args.engine_depth,
        args.pool_multiplier,
        args.max_candidates,
    )
    write_predictions(out_dir / "predictions.csv", fens)
    (out_dir / "selection_metrics.json").write_text(json.dumps(metrics, indent=2))
    close_engine()


if __name__ == "__main__":
    main()

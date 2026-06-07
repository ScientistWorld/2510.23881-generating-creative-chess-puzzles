from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from chess_metrics import close_engine, evaluate_fen, nearest_board_distance

MIN_SAMPLE_COUNT = 64


def read_fens(path: Path) -> list[str]:
    with path.open(newline="") as f:
        return [row["fen"] for row in csv.DictReader(f) if row.get("fen")]


def sample_volume_pct(sample_count: int) -> float:
    return min(100.0, 100.0 * sample_count / MIN_SAMPLE_COUNT)


def summarize(fens: list[str], reference_fens: list[str], max_depth: int) -> dict:
    if not fens:
        return {
            "legal_pct": 0.0,
            "unique_pct": 0.0,
            "counter_intuitive_pct": 0.0,
            "puzzle_pct": 0.0,
            "board_distance_self": 0.0,
            "board_distance_seed": 0.0,
            "mean_counter_reward": 0.0,
            "sample_volume_pct": 0.0,
            "sample_count": 0,
        }
    metrics = [evaluate_fen(fen, max_depth=max_depth) for fen in fens]
    legal = [m for m in metrics if m["legal"]]
    unique_positions = list(dict.fromkeys(fens))
    self_distances = []
    for i, fen in enumerate(unique_positions):
        others = unique_positions[:i] + unique_positions[i + 1 :]
        if others:
            self_distances.append(nearest_board_distance(fen, others))
    seed_distances = [nearest_board_distance(fen, reference_fens) for fen in unique_positions] if reference_fens else []
    n = len(fens)
    return {
        "legal_pct": 100.0 * len(legal) / n,
        "unique_pct": 100.0 * sum(1 for m in metrics if m["unique"]) / n,
        "counter_intuitive_pct": 100.0 * sum(1 for m in metrics if m["counter_intuitive"]) / n,
        "puzzle_pct": 100.0 * sum(1 for m in metrics if m["qualified_puzzle"]) / n,
        "board_distance_self": sum(self_distances) / len(self_distances) if self_distances else 0.0,
        "board_distance_seed": sum(seed_distances) / len(seed_distances) if seed_distances else 0.0,
        "mean_counter_reward": sum(m["counter_intuitive_reward"] for m in metrics) / n,
        "sample_volume_pct": sample_volume_pct(n),
        "sample_count": n,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--method-name", required=True)
    parser.add_argument("--seed-data", default="data/seed_puzzles.csv")
    parser.add_argument("--scores", default="scoring/scores.json")
    parser.add_argument("--max-depth", type=int, default=3)
    args = parser.parse_args()
    fens = read_fens(Path(args.predictions))
    ref_fens = read_fens(Path(args.seed_data)) if Path(args.seed_data).exists() else []
    result = summarize(fens, ref_fens, args.max_depth)
    scores_path = Path(args.scores)
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    if scores_path.exists():
        scores = json.loads(scores_path.read_text())
    else:
        scores = {"experiments": {}}
    scores.setdefault("experiments", {}).setdefault("scaled_puzzle_generation", {}).setdefault("results", {})
    scores["experiments"]["scaled_puzzle_generation"]["results"][args.method_name] = result
    scores_path.write_text(json.dumps(scores, indent=2, sort_keys=True))
    close_engine()


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from chess_metrics import close_engine, evaluate_fen, nearest_board_distance


def read_fens(path: Path) -> list[str]:
    with path.open(newline="") as f:
        return [row["fen"] for row in csv.DictReader(f) if row.get("fen")]


def board_part(fen: str) -> str:
    return fen.split()[0] if fen.split() else fen


def summarize(fens: list[str], max_depth: int) -> dict:
    if not fens:
        return {
            "sample_count": 0,
            "legal_pct": 0.0,
            "puzzle_pct": 0.0,
            "counter_intuitive_pct": 0.0,
            "engine_unique_pct": 0.0,
            "distinct_board_pct": 0.0,
            "most_common_board_pct": 0.0,
            "board_distance_self": 0.0,
            "mean_counter_reward": 0.0,
        }
    metrics = [evaluate_fen(fen, max_depth=max_depth) for fen in fens]
    boards = [board_part(fen) for fen in fens]
    counts = Counter(boards)
    unique_fens = list(dict.fromkeys(fens))
    self_distances = []
    for i, fen in enumerate(unique_fens):
        others = unique_fens[:i] + unique_fens[i + 1 :]
        if others:
            self_distances.append(nearest_board_distance(fen, others))
    n = len(fens)
    return {
        "sample_count": n,
        "legal_pct": 100.0 * sum(1 for item in metrics if item["legal"]) / n,
        "puzzle_pct": 100.0 * sum(1 for item in metrics if item["qualified_puzzle"]) / n,
        "counter_intuitive_pct": 100.0 * sum(1 for item in metrics if item["counter_intuitive"]) / n,
        "engine_unique_pct": 100.0 * sum(1 for item in metrics if item["unique"]) / n,
        "distinct_board_pct": 100.0 * len(counts) / n,
        "most_common_board_pct": 100.0 * max(counts.values()) / n,
        "board_distance_self": sum(self_distances) / len(self_distances) if self_distances else 0.0,
        "mean_counter_reward": sum(item["counter_intuitive_reward"] for item in metrics) / n,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--artifact",
        action="append",
        nargs=2,
        metavar=("METHOD", "PREDICTIONS"),
        required=True,
        help="Method name and predictions CSV. Repeat for each method to compare.",
    )
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--out", default="scoring/diversity_ablation_scores.json")
    args = parser.parse_args()

    results = {}
    for method_name, predictions in args.artifact:
        results[method_name] = summarize(read_fens(Path(predictions)), args.max_depth)

    payload = {
        "experiment": "diversity_filter_ablation",
        "description": (
            "Auxiliary reproduction of the paper's claim that novelty/entropy "
            "filtering helps avoid collapsed RL outputs."
        ),
        "metrics": {
            "puzzle_pct": "Benefit metric; higher means more qualified generated puzzles.",
            "distinct_board_pct": "Constraint metric; lower values indicate duplicate collapse.",
            "most_common_board_pct": "Constraint metric; higher values indicate collapse onto one board.",
            "board_distance_self": "Constraint metric; higher means internally more diverse boards.",
        },
        "results": results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    close_engine()


if __name__ == "__main__":
    main()

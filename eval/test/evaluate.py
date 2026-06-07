from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chess_metrics import close_engine, evaluate_fen, nearest_board_distance


EXPERIMENT = "scaled_puzzle_generation"
SLICE = "test"
SPLIT_SALT = "scaled_puzzle_generation_partition_v2"
SPLIT_FRACTION = 0.5
MIN_SLICE_SAMPLE_COUNT = 24


def read_fens(path: Path) -> list[str]:
    with path.open(newline="") as f:
        return [row["fen"] for row in csv.DictReader(f) if row.get("fen")]


def split_value(fen: str) -> float:
    digest = hashlib.sha256(f"{SPLIT_SALT}\n{fen}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(2**64)


def select_slice(fens: list[str]) -> list[str]:
    return [fen for fen in fens if split_value(fen) >= SPLIT_FRACTION]


def sample_volume_pct(sample_count: int) -> float:
    return min(100.0, 100.0 * sample_count / MIN_SLICE_SAMPLE_COUNT)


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


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def train_score_methods(path: Path) -> list[str]:
    scores = load_json(path)
    results = scores.get("experiments", {}).get(EXPERIMENT, {}).get("results", {})
    return sorted(results)


def train_manifest_paths(path: Path) -> dict[str, Path]:
    manifest = load_json(path)
    artifacts = manifest.get("artifacts", [])
    return {
        item["method_name"]: Path(item["predictions"])
        for item in artifacts
        if item.get("slice") == "train" and item.get("method_name") and item.get("predictions")
    }


def canonical_prediction_artifacts(outputs_dir: Path) -> dict[str, Path]:
    candidates = [
        ("random_legal_baseline", outputs_dir / "random_legal_baseline" / "predictions.csv"),
        ("supervised_transformer", outputs_dir / "method" / "supervised_predictions.csv"),
        ("rl_transformer_scaled", outputs_dir / "method" / "predictions.csv"),
    ]
    return {method_name: path for method_name, path in candidates if path.is_file()}


def discover_prediction_artifacts(outputs_dir: Path) -> dict[str, Path]:
    artifacts = canonical_prediction_artifacts(outputs_dir)
    claimed_paths = {path.resolve() for path in artifacts.values()}
    for path in sorted(outputs_dir.glob("*/predictions.csv")):
        if path.is_file() and path.resolve() not in claimed_paths:
            artifacts[path.parent.name] = path
    return artifacts


def find_prediction_path(method_name: str, outputs_dir: Path, manifest_paths: dict[str, Path]) -> Path:
    candidates = []
    if method_name in manifest_paths:
        candidates.append(manifest_paths[method_name])
    candidates.extend(
        [
            outputs_dir / method_name / "predictions.csv",
            Path("outputs") / method_name / "predictions.csv",
        ]
    )
    if method_name == "rl_transformer_scaled":
        candidates.append(Path("outputs/method/predictions.csv"))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not find predictions for {method_name}. Expected one of: "
        + ", ".join(str(path) for path in candidates)
    )


def load_scores(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {"experiments": {}}


def write_result(scores_path: Path, method_name: str, result: dict) -> None:
    scores = load_scores(scores_path)
    scores.setdefault("experiments", {}).setdefault(EXPERIMENT, {}).setdefault("results", {})
    scores["experiments"][EXPERIMENT]["results"][method_name] = result
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(scores, indent=2, sort_keys=True))


def write_manifest(manifest_path: Path, entries: list[dict]) -> None:
    manifest = {
        "slice": SLICE,
        "experiment": EXPERIMENT,
        "split_salt": SPLIT_SALT,
        "split_fraction": SPLIT_FRACTION,
        "selection_rule": "split_value >= split_fraction",
        "min_slice_sample_count": MIN_SLICE_SAMPLE_COUNT,
        "artifacts": entries,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("method_name", nargs="?")
    parser.add_argument("predictions", nargs="?")
    parser.add_argument("--seed-data", default="data/seed_puzzles.csv")
    parser.add_argument("--scores", default="scoring/scores_test.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument("--train-manifest", default="scoring/eval_train_artifacts.json")
    parser.add_argument("--manifest", default="scoring/eval_test_artifacts.json")
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--max-depth", type=int, default=3)
    args = parser.parse_args()

    outputs_dir = Path(args.outputs_dir)
    manifest_paths = train_manifest_paths(Path(args.train_manifest))
    if args.predictions:
        artifacts = [(args.method_name or Path(args.predictions).parent.name, Path(args.predictions))]
    elif args.method_name:
        artifacts = [(args.method_name, find_prediction_path(args.method_name, outputs_dir, manifest_paths))]
    else:
        methods = train_score_methods(Path(args.train_scores))
        if methods:
            artifacts = [
                (method_name, find_prediction_path(method_name, outputs_dir, manifest_paths))
                for method_name in methods
            ]
        else:
            discovered = discover_prediction_artifacts(outputs_dir)
            artifacts = sorted(discovered.items())
    if not artifacts:
        raise FileNotFoundError(
            f"No train score methods in {args.train_scores} and no prediction artifacts found under {outputs_dir}"
        )

    ref_fens = read_fens(Path(args.seed_data)) if Path(args.seed_data).exists() else []
    manifest_entries = []
    for method_name, predictions_path in artifacts:
        source_fens = read_fens(predictions_path)
        slice_fens = select_slice(source_fens)
        result = summarize(slice_fens, ref_fens, args.max_depth)
        write_result(Path(args.scores), method_name, result)
        manifest_entries.append(
            {
                "method_name": method_name,
                "predictions": str(predictions_path),
                "source_sample_count": len(source_fens),
                "slice_sample_count": len(slice_fens),
                "slice": SLICE,
            }
        )
    write_manifest(Path(args.manifest), manifest_entries)
    close_engine()


if __name__ == "__main__":
    main()

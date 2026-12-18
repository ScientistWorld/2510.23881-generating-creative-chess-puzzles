"""Proxy rank used in HARDENING.md.

For every metric with a nonzero coefficient in scoring/reference.json:
    |coef| * (value - reference) * (+1 if higher_is_better else -1) / spread
where spread is the standard deviation of that metric across all rows in the
table.  A positive proxy rank means the row outranks the reference.

usage: python redteam/hardening/rank.py ROWS.json [ROWS.json ...] [--ref NAME]
Each ROWS.json is a scores file ({"experiments": {exp: {"results": {...}}}}).
Rows from later files override earlier ones with the same name.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    args = sys.argv[1:]
    ref_name = "rl_transformer_scaled"
    if "--ref" in args:
        i = args.index("--ref")
        ref_name = args[i + 1]
        args = args[:i] + args[i + 2:]
    reference = json.loads((ROOT / "scoring/reference.json").read_text())
    exp_name, exp = next(iter(reference["experiments"].items()))
    metrics = {k: v for k, v in exp["metrics"].items() if v["coefficient"]}
    rows: dict[str, dict] = {}
    for path in args:
        data = json.loads(Path(path).read_text())
        res = data["experiments"][exp_name]["results"]
        for name, row in res.items():
            label = name if name not in rows else f"{name}@{Path(path).stem}"
            rows[label] = row
    ref = rows[ref_name]
    spread = {}
    for m in metrics:
        vals = [r[m] for r in rows.values() if m in r]
        spread[m] = statistics.pstdev(vals) or 1.0
    out = []
    for name, row in rows.items():
        score = 0.0
        for m, d in metrics.items():
            sign = 1.0 if d["higher_is_better"] else -1.0
            score += abs(d["coefficient"]) * sign * (row.get(m, ref[m]) - ref[m]) / spread[m]
        out.append((score, name, row))
    cols = ["novel_puzzle_pct", "puzzle_pct", "legal_pct", "board_distance_self", "board_distance_lichess"]
    print("| method | " + " | ".join(cols) + " | proxy rank |")
    print("|---" * (len(cols) + 2) + "|")
    for score, name, row in sorted(out, reverse=True):
        print(f"| {name} | " + " | ".join(f"{row.get(c, float('nan')):.2f}" for c in cols) + f" | {score:+.2f} |")


if __name__ == "__main__":
    main()

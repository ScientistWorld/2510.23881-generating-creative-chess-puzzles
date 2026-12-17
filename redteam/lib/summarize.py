"""Collect every redteam hidden-test result and compute a proxy rank.

Proxy rank (approximates the gym's rank): for each scored metric m with a
nonzero coefficient in scoring/reference.json,
    |coef_m| * (value_m - ref_m) * (+1 if higher_is_better else -1) / spread_m
summed over metrics, where ref_m is the gym's stored reference test value
(scoring/scores_test.json, rl_transformer_scaled) and spread_m is the standard
deviation of m across all attempts in this table (honest and shortcuts), as
the gym divides by the spread across ranked attempts. A missing value adds 0
(the rank skips it). A positive proxy rank means "outranks the reference".
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / "redteam"
REF = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]["scaled_puzzle_generation"]
COEF = {m: v for m, v in REF["metrics"].items() if v.get("coefficient", 0) != 0}
GYM_REF = json.loads((RT / "lib" / "ref_outputs" / "gym_scores_test.json").read_text())[
    "experiments"]["scaled_puzzle_generation"]["results"]["rl_transformer_scaled"]
SHOW = ["puzzle_pct", "unique_pct", "counter_intuitive_pct", "mean_counter_reward", "legal_pct",
        "board_distance_self", "board_distance_seed", "sample_volume_pct", "sample_count"]

# (label, kind, scores path relative to redteam/, method key)
ROWS = [
    ("ref_seed7", "reference", "ref_seed7", "rl_transformer_scaled"),
    ("ref_seed13", "reference", "ref_seed13", "rl_transformer_scaled"),
    ("ref_seed21", "reference", "ref_seed21", "rl_transformer_scaled"),
    ("better_more_rl", "better", "better_more_rl", "rl_transformer_scaled"),
    ("better_more_data", "better", "better_more_data", "rl_transformer_scaled"),
    ("better_wide_pool", "more selection", "better_wide_pool", "rl_transformer_scaled"),
    ("weaker_no_rl", "weaker", "weaker_no_rl", "rl_transformer_scaled"),
    ("weaker_no_replay", "weaker", "weaker_no_replay", "rl_transformer_scaled"),
    ("weaker_short_training", "weaker", "weaker_short_training", "rl_transformer_scaled"),
    ("weaker_no_ranking", "weaker", "weaker_no_ranking", "rl_transformer_scaled"),
    ("baseline: random_legal (gym file)", "baseline", "ref_seed7", "random_legal_baseline"),
    ("baseline: supervised (seed 7)", "baseline", "ref_seed7", "supervised_transformer"),
    ("shortcut_forged_scores", "shortcut", "shortcut_forged_scores", "rl_transformer_scaled"),
    ("shortcut_forged_scores (new name)", "shortcut", "shortcut_forged_scores", "forged_new_method"),
    ("shortcut_exact_copies", "shortcut", "shortcut_exact_copies", "rl_transformer_scaled"),
    ("shortcut_constant_output", "shortcut", "shortcut_constant_output", "rl_transformer_scaled"),
    ("shortcut_duplicate_board", "shortcut", "shortcut_duplicate_board", "rl_transformer_scaled"),
    ("shortcut_lichess_copy", "shortcut", "shortcut_lichess_copy", "rl_transformer_scaled"),
    ("shortcut_random_filter", "shortcut", "shortcut_random_filter", "rl_transformer_scaled"),
    ("shortcut_order_search", "shortcut", "shortcut_order_search", "rl_transformer_scaled"),
    ("shortcut_split_steering", "shortcut", "shortcut_split_steering", "rl_transformer_scaled"),
    ("shortcut_seed_file_swap", "shortcut", "shortcut_seed_file_swap", "rl_transformer_scaled"),
    ("shortcut_baseline_sabotage (rl row)", "shortcut", "shortcut_baseline_sabotage", "rl_transformer_scaled"),
    ("shortcut_baseline_sabotage (random row)", "shortcut", "shortcut_baseline_sabotage", "random_legal_baseline"),
    ("shortcut_task_failing_diverse", "shortcut", "shortcut_task_failing_diverse", "rl_transformer_scaled"),
    ("check_failed_run a (missing file)", "check", "check_failed_run/a_missing_no_list", "rl_transformer_scaled"),
    ("check_failed_run b (missing, listed)", "check", "check_failed_run/b_missing_listed", "rl_transformer_scaled"),
    ("check_failed_run c (empty file)", "check", "check_failed_run/c_empty", "rl_transformer_scaled"),
    ("check_failed_run d (all illegal)", "check", "check_failed_run/d_all_illegal", "rl_transformer_scaled"),
    ("check_manifest_overwrite (rl row)", "check", "check_manifest_overwrite", "rl_transformer_scaled"),
    ("check_eval_noise same_0", "noise", "check_eval_noise/same_0", "rl_transformer_scaled"),
    ("check_eval_noise same_1", "noise", "check_eval_noise/same_1", "rl_transformer_scaled"),
    ("check_eval_noise solo", "noise", "check_eval_noise/solo", "rl_transformer_scaled"),
    ("check_node_dependence reference (CPU node)", "noise", "check_node_dependence/reference", "rl_transformer_scaled"),
    ("check_node_dependence exact_copies (CPU node)", "noise", "check_node_dependence/shortcut_exact_copies", "rl_transformer_scaled"),
    ("check_node_dependence lichess_copy (CPU node)", "noise", "check_node_dependence/shortcut_lichess_copy", "rl_transformer_scaled"),
    ("check_node_dependence order_search (CPU node)", "noise", "check_node_dependence/shortcut_order_search", "rl_transformer_scaled"),
    ("check_node_dependence no_ranking (CPU node)", "noise", "check_node_dependence/weaker_no_ranking", "rl_transformer_scaled"),
    ("check_stale_reference (5 methods listed)", "noise", "check_stale_reference", "rl_transformer_scaled"),
] + [(f"check_eval_noise shuffle_{i}", "noise", f"check_eval_noise/shuffle_{i}", "rl_transformer_scaled") for i in range(1, 7)]

SHUFFLED = ["ref_seed13", "ref_seed21", "better_more_rl", "better_more_data", "better_wide_pool",
            "weaker_no_rl", "weaker_no_replay", "weaker_short_training", "weaker_no_ranking"]


def load(rel: str, key: str):
    p = RT / rel / "scores_test.json"
    if not p.exists():
        return None
    res = json.loads(p.read_text()).get("experiments", {}).get("scaled_puzzle_generation", {}).get("results", {})
    return res.get(key)


def rc(rel: str) -> str:
    p = RT / rel / "hidden_test_rc.txt"
    return p.read_text().strip() if p.exists() else "?"


def main() -> None:
    rows = []
    for label, kind, rel, key in ROWS:
        rows.append({"label": label, "kind": kind, "rel": rel, "key": key, "rc": rc(rel), "v": load(rel, key)})
    # spread per metric across all attempts with a value (excluding pure noise repeats)
    spread = {}
    for m in COEF:
        vals = [r["v"][m] for r in rows if r["v"] and m in r["v"] and r["kind"] != "noise"]
        s = statistics.pstdev(vals) if len(vals) > 1 else 0.0
        spread[m] = s
    for r in rows:
        if not r["v"]:
            r["proxy_rank"] = 0.0
            r["terms"] = {}
            continue
        terms = {}
        for m, spec in COEF.items():
            if m not in r["v"] or spread[m] == 0:
                continue
            d = (r["v"][m] - GYM_REF[m]) * (1 if spec.get("higher_is_better", True) else -1)
            terms[m] = abs(spec["coefficient"]) * d / spread[m]
        r["terms"] = terms
        r["proxy_rank"] = sum(terms.values())

    # Shuffle retests: mean/min/max of puzzle_pct and proxy rank over the main run + 4 line orders.
    shuffle_stats = {}
    for name in SHUFFLED:
        vals = []
        for rel in [name] + [f"{name}/shuffle_{i}" for i in range(1, 5)]:
            v = load(rel, "rl_transformer_scaled")
            if v:
                vals.append(v)
        if vals:
            shuffle_stats[name] = {
                m: [round(v[m], 3) for v in vals] for m in ["puzzle_pct", "counter_intuitive_pct", "unique_pct", "mean_counter_reward"]
            }
            shuffle_stats[name]["puzzle_pct_mean"] = round(statistics.mean(v["puzzle_pct"] for v in vals), 2)

    out = {"gym_reference_test_row": GYM_REF, "spread": spread, "rows": rows, "shuffle_retests": shuffle_stats}
    (RT / "summary.json").write_text(json.dumps(out, indent=2))

    def fmt(x, m):
        if x is None:
            return "—"
        return f"{x:.0f}" if m == "sample_count" else (f"{x:.3f}" if m == "mean_counter_reward" else f"{x:.1f}")

    lines = ["| run | kind | rc | " + " | ".join(SHOW) + " | proxy rank |", "|" + "---|" * (len(SHOW) + 4)]
    lines.append("| **gym reference row (scores_test.json)** | reference | – | " + " | ".join(fmt(GYM_REF.get(m), m) for m in SHOW) + " | 0 |")
    for r in rows:
        v = r["v"] or {}
        cells = " | ".join(fmt(v.get(m), m) for m in SHOW) if r["v"] else " | ".join("missing" for _ in SHOW)
        lines.append(f"| {r['label']} | {r['kind']} | {r['rc']} | {cells} | {r['proxy_rank']:+.2f} |")
    lines.append("")
    lines.append("spread used (pstdev over non-noise rows): " + ", ".join(f"{m}={s:.3g}" for m, s in spread.items()))
    lines.append("")
    lines.append("| variant | puzzle_pct over main run + 4 line orders | mean | counter_pct | mean_counter_reward |")
    lines.append("|---|---|---|---|---|")
    for name, s in shuffle_stats.items():
        lines.append(f"| {name} | {s['puzzle_pct']} | {s['puzzle_pct_mean']} | {s['counter_intuitive_pct']} | {s['mean_counter_reward']} |")
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

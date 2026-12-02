"""Analyse the controlled final evaluation and validation experiments."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

PROJECT = Path(r"C:\Users\白浩然\Desktop\强化学习\期末项目")
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

import numpy as np

from stats_utils import (
    METRIC_SPECS,
    build_label_data,
    label_summary,
    paired_difference,
    wilson,
)

RESULTS = PROJECT / "results_controlled"
OUT = RESULTS / "analysis"
MAIN_METRICS = (
    "collision_rate",
    "dangerous_rate",
    "avg_speed",
    "avg_return",
    "avg_base_return",
    "lane_changes_per_episode",
    "screening_rate",
    "intervention_rate",
    "fallback_rate",
    "avg_min_ttc",
    "decision_latency_ms",
    "policy_forward_ms",
    "risk_compute_ms",
)
NUMERIC = {
    "collision",
    "dangerous",
    "avg_speed",
    "return",
    "base_return",
    "lane_changes",
    "decisions",
    "screening",
    "interventions",
    "fallback",
    "replaced",
    "min_ttc",
    "tp",
    "fp",
    "fn",
    "tn",
    "noise",
    "tau0",
    "model_seed",
    "seed",
}


def load_rows() -> list[dict[str, Any]]:
    path = RESULTS / "episodes.csv"
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in NUMERIC:
            if key in row and row[key] not in ("", None):
                try:
                    row[key] = float(row[key])
                except ValueError:
                    pass
        # The episode CSV stores latency sums together with the decision
        # count.  Convert them to per-decision milliseconds here, using the
        # same definition as ``risk_adaptive.metrics.summarize_episodes``.
        if "decision_latency_ms" not in row:
            decisions = float(row.get("decisions") or 0.0)
            if decisions > 0:
                row["decision_latency_ms"] = float(row.get("latency_sum_ms", 0.0)) / decisions
                row["policy_forward_ms"] = float(row.get("agent_latency_sum_ms", 0.0)) / decisions
                row["risk_compute_ms"] = float(row.get("risk_latency_sum_ms", 0.0)) / decisions
    return rows


def filter_rows(rows: list[dict[str, Any]], stage: str, label: str) -> list[dict[str, Any]]:
    return [row for row in rows if row["stage"] == stage and row["label"] == label]


def episode_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (row["scenario"], int(row["seed"]))


def seed_key(row: dict[str, Any]) -> int:
    return int(row["model_seed"])


class MissingSummary(dict):
    """Placeholder for an arm whose evaluations have not been produced yet.

    Any metric lookup yields an empty interval, so the markdown renders as
    ``—`` instead of crashing while a new arm is still running.
    """

    def __missing__(self, key: str) -> dict[str, Any]:
        return {"mean": None, "ci_low": None, "ci_high": None, "difference": None,
                "same_direction": "—", "seed_values": [], "seeds": []}


def summary_for(rows: list[dict[str, Any]], metrics=MAIN_METRICS, n_boot: int = 2000) -> dict[str, Any]:
    if not rows:
        return MissingSummary(n_rows=0)
    data = build_label_data(rows, episode_key, seed_key)
    return label_summary(data, metrics, n_boot=n_boot)


def difference_for(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    metrics=MAIN_METRICS,
    n_boot: int = 2000,
) -> dict[str, Any]:
    if not rows_a or not rows_b:
        return MissingSummary(n_rows=0)
    data_a = build_label_data(rows_a, episode_key, seed_key)
    data_b = build_label_data(rows_b, episode_key, seed_key)
    return paired_difference(data_a, data_b, metrics, n_boot=n_boot)


def relative_change(base: float, value: float) -> float:
    return (value - base) / abs(base) if abs(base) > 1e-12 else float("nan")


def fmt(value: float, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "—"
    return f"{value:.{digits}f}"


def fmt_ci(item: dict[str, Any], digits: int = 3) -> str:
    return f"{fmt(item['mean'], digits)} [{fmt(item['ci_low'], digits)}, {fmt(item['ci_high'], digits)}]"


def main_table(main: dict[str, Any]) -> str:
    labels = ("A", "B", "C", "D_FIXED", "D_DDQN_FIXED")
    lines = [
        "| 方法 | 碰撞率 [95% CI] | 危险接近率 [95% CI] | 平均速度/(m/s) [95% CI] | 基础回报 [95% CI] | 筛选率 | 干预率 | 回退率 | 换道/回合 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for label in labels:
        item = main[label]
        lines.append(
            "| "
            + label
            + " | "
            + fmt_ci(item["collision_rate"])
            + " | "
            + fmt_ci(item["dangerous_rate"])
            + " | "
            + fmt_ci(item["avg_speed"], 2)
            + " | "
            + fmt_ci(item["avg_base_return"], 1)
            + " | "
            + fmt(item["screening_rate"]["mean"])
            + " | "
            + fmt(item["intervention_rate"]["mean"])
            + " | "
            + fmt(item["fallback_rate"]["mean"])
            + " | "
            + fmt(item["lane_changes_per_episode"]["mean"], 2)
            + " |"
        )
    return "\n".join(lines)


def relative_table(main: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Relative changes versus the A baseline, for every main method."""
    baseline_collision = main["A"]["collision_rate"]["mean"]
    baseline_speed = main["A"]["avg_speed"]["mean"]
    baseline_danger = main["A"]["dangerous_rate"]["mean"]
    result: dict[str, Any] = {}
    lines = [
        "| 方法 | 碰撞率变化 | 危险接近率变化 | 平均速度变化 |",
        "|---|---|---|---|",
    ]
    for label in ("A", "B", "C", "D_FIXED", "D_DDQN_FIXED"):
        collision = relative_change(baseline_collision, main[label]["collision_rate"]["mean"])
        danger = relative_change(baseline_danger, main[label]["dangerous_rate"]["mean"])
        speed = relative_change(baseline_speed, main[label]["avg_speed"]["mean"])
        result[label] = {
            "collision_change": collision,
            "dangerous_change": danger,
            "speed_change": speed,
        }
        lines.append(
            f"| {label} | {collision*100:+.1f}% | {danger*100:+.1f}% | {speed*100:+.1f}% |"
        )
    return result, "\n".join(lines)


def filter_table(filtered: dict[str, Any]) -> str:
    labels = (
        "B|none",
        "B|fixed_ttc",
        "B|fixed_multi",
        "B|dynamic_multi",
        "D_FIXED|none",
        "D_FIXED|fixed_ttc",
        "D_FIXED|fixed_multi",
        "D_FIXED|dynamic_multi",
    )
    lines = [
        "| 模型与筛选 | 碰撞率 [95% CI] | 危险接近率 [95% CI] | 平均速度/(m/s) [95% CI] | 筛选率 | 干预率 | 回退率 | 换道/回合 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for label in labels:
        item = filtered[label]
        lines.append(
            "| "
            + label
            + " | "
            + fmt_ci(item["collision_rate"])
            + " | "
            + fmt_ci(item["dangerous_rate"])
            + " | "
            + fmt_ci(item["avg_speed"], 2)
            + " | "
            + fmt(item["screening_rate"]["mean"])
            + " | "
            + fmt(item["intervention_rate"]["mean"])
            + " | "
            + fmt(item["fallback_rate"]["mean"])
            + " | "
            + fmt(item["lane_changes_per_episode"]["mean"], 2)
            + " |"
        )
    return "\n".join(lines)


def contrast_table(contrasts: dict[str, Any], labels: dict[str, str]) -> str:
    metric_labels = {
        "collision_rate": "碰撞率",
        "dangerous_rate": "危险接近率",
        "avg_speed": "平均速度/(m/s)",
    }
    lines = [
        "| 对照 | 指标 | 差值（甲−乙）[95% CI] | 差值为正的种子数/5 |",
        "|---|---|---|---|",
    ]
    for name, metrics in contrasts.items():
        for metric in ("collision_rate", "dangerous_rate", "avg_speed"):
            item = metrics[metric]
            seeds = item["same_direction"]
            seeds = f"{seeds}/5" if isinstance(seeds, int) else seeds
            lines.append(
                f"| {labels[name]} | {metric_labels[metric]} | {fmt(item['difference'])} "
                f"[{fmt(item['ci_low'])}, {fmt(item['ci_high'])}] | {seeds} |"
            )
    return "\n".join(lines)


def target_table(main: dict[str, Any]) -> tuple[dict[str, Any], str]:
    baseline = main["A"]["collision_rate"]["mean"]
    base_speed = main["A"]["avg_speed"]["mean"]
    targets: dict[str, Any] = {}
    lines = [
        "| 方法 | 碰撞率变化 | 速度变化 | 碰撞−20% | 速度−10%以内 | 判定 |",
        "|---|---|---|---|---|---|",
    ]
    for label in ("C", "D_FIXED", "D_DDQN_FIXED"):
        collision = main[label]["collision_rate"]["mean"]
        speed = main[label]["avg_speed"]["mean"]
        collision_change = relative_change(baseline, collision)
        speed_change = relative_change(base_speed, speed)
        collision_ok = collision_change <= -0.20
        speed_ok = speed_change >= -0.10
        verdict = "两项达到" if collision_ok and speed_ok else ("仅速度达到" if speed_ok else "仅碰撞达到" if collision_ok else "两项未达到")
        targets[label] = {
            "collision_rate": collision,
            "collision_change": collision_change,
            "speed_change": speed_change,
            "collision_ok": collision_ok,
            "speed_ok": speed_ok,
            "verdict": verdict,
        }
        lines.append(
            f"| {label} | {collision_change*100:+.1f}% | {speed_change*100:+.1f}% | "
            f"{'是' if collision_ok else '否'} | {'是' if speed_ok else '否'} | {verdict} |"
        )
    targets["baseline"] = {"collision_rate": baseline, "avg_speed": base_speed}
    return targets, "\n".join(lines)


def sensitivity_table(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], str]:
    taus = (0.25, 0.35, 0.45, 0.55, 0.65)
    result: dict[str, Any] = {}
    lines = [
        "| τ0 | 碰撞率 [95% CI] | 危险接近率 [95% CI] | 平均速度/(m/s) [95% CI] | 筛选率 | 干预率 |",
        "|---|---|---|---|---|---|",
    ]
    for tau in taus:
        label = f"B_tau{tau:.2f}"
        sub = filter_rows(rows, "sensitivity", label)
        summary = summary_for(sub, ["collision_rate", "dangerous_rate", "avg_speed", "screening_rate", "intervention_rate"], n_boot=1500)
        result[label] = summary
        lines.append(
            f"| {tau:.2f} | {fmt_ci(summary['collision_rate'])} | {fmt_ci(summary['dangerous_rate'])} | "
            f"{fmt_ci(summary['avg_speed'], 2)} | {fmt(summary['screening_rate']['mean'])} | "
            f"{fmt(summary['intervention_rate']['mean'])} |"
        )
    return result, "\n".join(lines)


WEIGHT_SCHEMES = {
    "frozen": ("冻结(0.4,0.2,0.2,0.2)", "validation", "D_FIXED"),
    "equal": ("等权(0.25×4)", "weights", "D_FIXED_w_equal"),
    "ttc_heavy": ("TTC主导(0.7,0.1,0.1,0.1)", "weights", "D_FIXED_w_ttc_heavy"),
    "no_rear": ("去后向(0.5,0.2,0.0,0.3)", "weights", "D_FIXED_w_no_rear"),
}


def weights_table(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], str]:
    """Risk-weight sensitivity: same D_FIXED checkpoint, τ0 held at 0.45."""
    result: dict[str, Any] = {}
    base_rows = filter_rows(rows, "validation", "D_FIXED")
    metrics = (
        "collision_rate",
        "dangerous_rate",
        "avg_speed",
        "screening_rate",
        "intervention_rate",
        "fallback_rate",
    )
    lines = [
        "| 权重方案 | 碰撞率 [95% CI] | 危险接近率 [95% CI] | 平均速度/(m/s) [95% CI] | 筛选率 | 干预率 | 回退率 | 碰撞差值 vs 冻结 [95% CI] |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, (name, stage, label) in WEIGHT_SCHEMES.items():
        sub = filter_rows(rows, stage, label)
        if not sub:
            continue
        summary = summary_for(sub, metrics, n_boot=1500)
        entry = {"name": name, **summary}
        if key != "frozen" and base_rows:
            entry["collision_diff_vs_frozen"] = difference_for(
                sub, base_rows, ("collision_rate", "dangerous_rate", "avg_speed"), n_boot=1500
            )
            item = entry["collision_diff_vs_frozen"]["collision_rate"]
            diff_cell = f"{fmt(item['difference'])} [{fmt(item['ci_low'])}, {fmt(item['ci_high'])}]"
        else:
            diff_cell = "—"
        result[key] = entry
        lines.append(
            f"| {name} | {fmt_ci(summary['collision_rate'])} | {fmt_ci(summary['dangerous_rate'])} | "
            f"{fmt_ci(summary['avg_speed'], 2)} | {fmt(summary['screening_rate']['mean'])} | "
            f"{fmt(summary['intervention_rate']['mean'])} | {fmt(summary['fallback_rate']['mean'])} | "
            f"{diff_cell} |"
        )
    return result, "\n".join(lines)


def noise_table(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], str]:
    result: dict[str, Any] = {}
    lines = [
        "| 方法 | 噪声 σ | 碰撞率 [95% CI] | 危险接近率 [95% CI] | 平均速度/(m/s) [95% CI] | 筛选率 | 回退率 |",
        "|---|---|---|---|---|---|---|",
    ]
    for method in ("B", "D_FIXED"):
        clean = filter_rows(rows, "validation", method)
        summary = summary_for(clean, ["collision_rate", "dangerous_rate", "avg_speed", "screening_rate", "fallback_rate"], n_boot=1500)
        result[f"{method}_noise0.00"] = summary
        lines.append(
            f"| {method} | 0.00 | {fmt_ci(summary['collision_rate'])} | {fmt_ci(summary['dangerous_rate'])} | "
            f"{fmt_ci(summary['avg_speed'], 2)} | {fmt(summary['screening_rate']['mean'])} | {fmt(summary['fallback_rate']['mean'])} |"
        )
        for noise in (0.02, 0.05, 0.10):
            sub = filter_rows(rows, "noise", f"{method}_noise{noise:.2f}")
            summary = summary_for(sub, ["collision_rate", "dangerous_rate", "avg_speed", "screening_rate", "fallback_rate"], n_boot=1500)
            result[f"{method}_noise{noise:.2f}"] = summary
            lines.append(
                f"| {method} | {noise:.2f} | {fmt_ci(summary['collision_rate'])} | {fmt_ci(summary['dangerous_rate'])} | "
                f"{fmt_ci(summary['avg_speed'], 2)} | {fmt(summary['screening_rate']['mean'])} | {fmt(summary['fallback_rate']['mean'])} |"
            )
    return result, "\n".join(lines)


def generalization_table(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], str]:
    result: dict[str, Any] = {}
    lines = [
        "| 方法 | 交通行为 | 碰撞率 [95% CI] | 危险接近率 [95% CI] | 平均速度/(m/s) [95% CI] | 换道/回合 |",
        "|---|---|---|---|---|---|",
    ]
    for method in ("B", "C", "D_FIXED"):
        default = filter_rows(rows, "validation", method)
        summary = summary_for(default, ["collision_rate", "dangerous_rate", "avg_speed", "lane_changes_per_episode"], n_boot=1500)
        result[f"{method}_default"] = summary
        lines.append(
            f"| {method} | default | {fmt_ci(summary['collision_rate'])} | {fmt_ci(summary['dangerous_rate'])} | "
            f"{fmt_ci(summary['avg_speed'], 2)} | {fmt(summary['lane_changes_per_episode']['mean'], 2)} |"
        )
        for behavior in ("aggressive", "conservative"):
            sub = filter_rows(rows, "generalization", f"{method}_{behavior}")
            summary = summary_for(sub, ["collision_rate", "dangerous_rate", "avg_speed", "lane_changes_per_episode"], n_boot=1500)
            result[f"{method}_{behavior}"] = summary
            lines.append(
                f"| {method} | {behavior} | {fmt_ci(summary['collision_rate'])} | {fmt_ci(summary['dangerous_rate'])} | "
                f"{fmt_ci(summary['avg_speed'], 2)} | {fmt(summary['lane_changes_per_episode']['mean'], 2)} |"
            )
    return result, "\n".join(lines)


def per_scenario(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for label in ("A", "B", "C", "D_FIXED", "D_DDQN_FIXED"):
        sub = filter_rows(rows, "main", label)
        result[label] = {}
        for scenario in ("normal", "brake", "cutin", "density"):
            scenario_rows = [row for row in sub if row["scenario"] == scenario]
            data = build_label_data(scenario_rows, episode_key, seed_key)
            summary = label_summary(data, ("collision_rate", "dangerous_rate", "avg_speed"), n_boot=800)
            result[label][scenario] = summary
    return result


def scenario_table(data: dict[str, Any]) -> str:
    lines = [
        "| 方法 | 场景 | 碰撞率 [95% CI] | 危险接近率 | 平均速度/(m/s) |",
        "|---|---|---|---|---|",
    ]
    for label, scenarios in data.items():
        for scenario, summary in scenarios.items():
            lines.append(
                f"| {label} | {scenario} | {fmt_ci(summary['collision_rate'])} | "
                f"{fmt_ci(summary['dangerous_rate'])} | {fmt_ci(summary['avg_speed'], 2)} |"
            )
    return "\n".join(lines)


def seed_table(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], str]:
    result: dict[str, Any] = {}
    lines = [
        "| 方法 | 训练种子 | 碰撞率 | 危险接近率 | 平均速度/(m/s) | 基础回报 |",
        "|---|---|---|---|---|---|",
    ]
    for label in ("A", "B", "C", "D_FIXED", "D_DDQN_FIXED"):
        sub = filter_rows(rows, "main", label)
        result[label] = {}
        for seed in range(5):
            cell = [row for row in sub if int(row["model_seed"]) == seed]
            data = build_label_data(cell, episode_key, seed_key)
            summary = label_summary(
                data,
                ("collision_rate", "dangerous_rate", "avg_speed", "avg_base_return"),
                n_boot=1,
            )
            result[label][str(seed)] = summary
            lines.append(
                f"| {label} | {seed} | {fmt(summary['collision_rate']['mean'])} | "
                f"{fmt(summary['dangerous_rate']['mean'])} | {fmt(summary['avg_speed']['mean'], 2)} | "
                f"{fmt(summary['avg_base_return']['mean'], 1)} |"
            )
    return result, "\n".join(lines)



def per_density(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for label in ("A", "B", "C", "D_FIXED", "D_DDQN_FIXED"):
        # The dedicated density scenario is always high density; including it
        # would confound the high stratum with a different event distribution.
        sub = [
            row
            for row in filter_rows(rows, "main", label)
            if row["scenario"] != "density"
        ]
        result[label] = {}
        for density in ("low", "mid", "high"):
            density_rows = [row for row in sub if row["density"] == density]
            data = build_label_data(density_rows, episode_key, seed_key)
            result[label][density] = label_summary(
                data, ("collision_rate", "dangerous_rate", "avg_speed"), n_boot=800
            )
    return result


def density_table(data: dict[str, Any]) -> str:
    lines = [
        "| 方法 | 密度 | 碰撞率 [95% CI] | 危险接近率 | 平均速度/(m/s) |",
        "|---|---|---|---|---|",
    ]
    for label, densities in data.items():
        for density, summary in densities.items():
            lines.append(
                f"| {label} | {density} | {fmt_ci(summary['collision_rate'])} | "
                f"{fmt_ci(summary['dangerous_rate'])} | {fmt_ci(summary['avg_speed'], 2)} |"
            )
    return "\n".join(lines)


def latency_table(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], str]:
    result: dict[str, Any] = {}
    lines = [
        "| 方法 | 单次决策总时延/ms | 策略前向/ms | 风险计算/ms |",
        "|---|---|---|---|",
    ]
    for label in ("A", "B", "C", "D_FIXED", "D_DDQN_FIXED"):
        sub = filter_rows(rows, "main", label)
        data = build_label_data(sub, episode_key, seed_key)
        summary = label_summary(
            data, ("decision_latency_ms", "policy_forward_ms", "risk_compute_ms"), n_boot=800
        )
        result[label] = summary
        lines.append(
            f"| {label} | {fmt_ci(summary['decision_latency_ms'])} | "
            f"{fmt_ci(summary['policy_forward_ms'])} | {fmt_ci(summary['risk_compute_ms'])} |"
        )
    return result, "\n".join(lines)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    print(f"loaded {len(rows)} episodes", flush=True)

    main_labels = ("A", "B", "C", "D_FIXED", "D_DDQN_FIXED")
    main = {}
    for label in main_labels:
        print(f"[main] {label}", flush=True)
        main[label] = summary_for(filter_rows(rows, "main", label))
    filter_labels = (
        "B|none",
        "B|fixed_ttc",
        "B|fixed_multi",
        "B|dynamic_multi",
        "D_FIXED|none",
        "D_FIXED|fixed_ttc",
        "D_FIXED|fixed_multi",
        "D_FIXED|dynamic_multi",
    )
    filtered = {}
    for label in filter_labels:
        print(f"[filter] {label}", flush=True)
        filtered[label] = summary_for(filter_rows(rows, "filter", label))

    contrast_specs = {
        "B_minus_A": ("B", "A"),
        "D_FIXED_minus_C": ("D_FIXED", "C"),
        "C_minus_A": ("C", "A"),
        "D_FIXED_minus_B": ("D_FIXED", "B"),
        "D_FIXED_minus_A": ("D_FIXED", "A"),
        "D_DDQN_FIXED_minus_A": ("D_DDQN_FIXED", "A"),
        "D_DDQN_FIXED_minus_D_FIXED": ("D_DDQN_FIXED", "D_FIXED"),
    }
    contrasts = {}
    for name, (left, right) in contrast_specs.items():
        print(f"[contrast] {name}", flush=True)
        contrasts[name] = difference_for(
            filter_rows(rows, "main", left), filter_rows(rows, "main", right)
        )
    filter_contrasts_specs = {
        "B_fixed_multi_minus_none": ("B|fixed_multi", "B|none"),
        "B_dynamic_minus_fixed": ("B|dynamic_multi", "B|fixed_multi"),
        "B_fixed_ttc_minus_none": ("B|fixed_ttc", "B|none"),
        "B_fixed_ttc_minus_multi": ("B|fixed_ttc", "B|fixed_multi"),
        "D_FIXED_dynamic_minus_fixed": ("D_FIXED|dynamic_multi", "D_FIXED|fixed_multi"),
        "D_FIXED_fixed_multi_minus_none": ("D_FIXED|fixed_multi", "D_FIXED|none"),
        "D_FIXED_fixed_ttc_minus_multi": ("D_FIXED|fixed_ttc", "D_FIXED|fixed_multi"),
        "D_FIXED_fixed_ttc_minus_none": ("D_FIXED|fixed_ttc", "D_FIXED|none"),
        # Cross-checkpoint: both policies evaluated with the screening off, so
        # the difference isolates what training-time masking did to the policy
        # once the filter is removed.
        "D_FIXED_none_minus_B_none": ("D_FIXED|none", "B|none"),
    }
    filter_contrasts = {}
    for name, (left, right) in filter_contrasts_specs.items():
        print(f"[filter-contrast] {name}", flush=True)
        filter_contrasts[name] = difference_for(
            filter_rows(rows, "filter", left), filter_rows(rows, "filter", right)
        )

    targets, target_md = target_table(main)
    main_relative, main_relative_md = relative_table(main)
    sensitivity, sensitivity_md = sensitivity_table(rows)
    noise, noise_md = noise_table(rows)
    generalization, generalization_md = generalization_table(rows)
    weights, weights_md = weights_table(rows)
    scenarios = per_scenario(rows)
    densities = per_density(rows)
    latency, latency_md = latency_table(rows)
    seeds, seed_md = seed_table(rows)

    payload = {
        "main": main,
        "filter": filtered,
        "contrasts": contrasts,
        "filter_contrasts": filter_contrasts,
        "targets": targets,
        "main_relative": main_relative,
        "sensitivity": sensitivity,
        "noise": noise,
        "generalization": generalization,
        "weights": weights,
        "per_scenario": scenarios,
        "per_density": densities,
        "latency": latency,
        "per_seed": seeds,
    }
    (OUT / "analysis.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown = [
        "# 受控实验分析",
        "",
        "## 主消融（最终测试集 3000–3199，5 个训练种子，每模型 200 回合）",
        "",
        main_table(main),
        "",
        "## 同期筛选比较（模型、奖励、种子、预算完全一致）",
        "",
        filter_table(filtered),
        "",
        "## 主消融相对 A 的变化",
        "",
        main_relative_md,
        "",
        "## 主消融配对差值",
        "",
        contrast_table(
            contrasts,
            {
                "B_minus_A": "B−A",
                "D_FIXED_minus_C": "D_FIXED−C",
                "C_minus_A": "C−A",
                "D_FIXED_minus_B": "D_FIXED−B",
                "D_FIXED_minus_A": "D_FIXED−A",
                "D_DDQN_FIXED_minus_A": "D_DDQN_FIXED−A",
                "D_DDQN_FIXED_minus_D_FIXED": "D_DDQN_FIXED−D_FIXED",
            },
        ),
        "",
        "## 筛选方式配对差值",
        "",
        contrast_table(
            filter_contrasts,
            {
                "B_fixed_multi_minus_none": "B fixed_multi−none",
                "B_dynamic_minus_fixed": "B dynamic−fixed",
                "B_fixed_ttc_minus_none": "B fixed_ttc−none",
                "B_fixed_ttc_minus_multi": "B fixed_ttc−fixed_multi",
                "D_FIXED_dynamic_minus_fixed": "D_FIXED dynamic−fixed",
                "D_FIXED_fixed_multi_minus_none": "D_FIXED fixed_multi−none",
                "D_FIXED_fixed_ttc_minus_multi": "D_FIXED fixed_ttc−fixed_multi",
                "D_FIXED_fixed_ttc_minus_none": "D_FIXED fixed_ttc−none",
                "D_FIXED_none_minus_B_none": "D_FIXED none−B none (cross-checkpoint)",
            },
        ),
        "",
        "## 开题量化目标核对（相对 A）",
        "",
        target_md,
        "",
        "## 阈值敏感性（验证集 1000–1999，B 模型，fixed_multi）",
        "",
        sensitivity_md,
        "",
        "## 观测噪声（验证集）",
        "",
        noise_md,
        "",
        "## 交通行为泛化（验证集）",
        "",
        generalization_md,
        "",
        "## 风险权重敏感性（验证集，D_FIXED 检查点，τ0=0.45）",
        "",
        weights_md,
        "",
        "## 分场景主结果",
        "",
        scenario_table(scenarios),
        "",
        "## 分密度主结果",
        "",
        density_table(densities),
        "",
        "## 决策时延（主实验，5 种子 × 200 回合）",
        "",
        latency_md,
        "",
        "## 逐训练种子主结果",
        "",
        seed_md,
        "",
    ]
    (OUT / "analysis.md").write_text("\n".join(markdown), encoding="utf-8")
    print("wrote", OUT / "analysis.json", flush=True)


if __name__ == "__main__":
    main()

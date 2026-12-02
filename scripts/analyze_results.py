"""Build analysis tables (per-seed paired comparisons, targets, robustness).

Reads ``results/<stage>/summary.csv`` produced by ``scripts/evaluate_parallel.py``
and writes ``results/analysis_tables.md`` plus ``results/analysis.json``.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Iterable

PROJECT = Path(r"C:\Users\白浩然\Desktop\强化学习\期末项目")
RESULTS = PROJECT / "results"

ORDER = {
    "ablation": ["A", "B", "C", "D"],
    "threshold": ["TTC_FIXED", "MULTI_FIXED", "MULTI_DYNAMIC"],
    "algorithm": ["D_DQN", "D_DDQN"],
    "mechanism": ["A_filter_off", "A_filter_on", "D_filter_off", "D_filter_on"],
    "generalization": ["D"],
    "noise": ["A", "D"],
}

COLUMNS = [
    ("collision_rate", "碰撞率", 3),
    ("dangerous_rate", "危险接近率", 3),
    ("avg_speed", "平均速度", 2),
    ("avg_base_return", "基础回报", 1),
    ("lane_changes_per_episode", "变道/回合", 2),
    ("screening_rate", "筛选率", 3),
    ("intervention_rate", "干预率", 3),
    ("fallback_rate", "回退率", 4),
    ("prediction_precision", "预测精确率", 3),
    ("prediction_recall", "预测召回率", 3),
    ("decision_latency_ms", "决策时延/ms", 2),
]


def _read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _number(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _fmt(value: Any, digits: int = 3) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "-"
    if not math.isfinite(number):
        return "-"
    return f"{number:.{digits}f}"


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def _std(values: Iterable[float]) -> float:
    values = list(values)
    if len(values) < 2:
        return 0.0
    mean = _mean(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))


def _group(stage: str) -> dict[str, dict[int, dict[str, Any]]]:
    rows = [
        row
        for row in _read_csv(RESULTS / stage / "summary.csv")
        if row.get("scope") == "overall"
    ]
    grouped: dict[str, dict[int, dict[str, Any]]] = {}
    for row in rows:
        run = str(row["run"])
        seed = int(float(row["seed"]))
        grouped.setdefault(run, {})[seed] = row
    return grouped


def _ordered_runs(stage: str, grouped: dict[str, Any]) -> list[str]:
    preferred = [run for run in ORDER.get(stage, []) if run in grouped]
    rest = sorted(run for run in grouped if run not in preferred)
    return preferred + rest


def _metric_row(run: str, seeds: dict[int, dict[str, Any]], metric: str, digits: int) -> str:
    values = [_number(seeds[seed].get(metric)) for seed in sorted(seeds)]
    mean = _mean(values)
    std = _std(values)
    per_seed = "/".join(_fmt(value, digits) for value in values)
    return f"{_fmt(mean, digits)} ± {_fmt(std, digits)} ({per_seed})"


def _stage_table(stage: str) -> list[str]:
    grouped = _group(stage)
    if not grouped:
        return []
    runs = _ordered_runs(stage, grouped)
    header = (
        "| 方法 | 种子 | 碰撞率 均值±标准差（各种子） | 危险接近率 | 平均速度 | 基础回报 | "
        "变道/回合 | 筛选率 | 干预率 | 回退率 | 预测精确率 | 预测召回率 | 时延/ms |"
    )
    lines = [header, "|" + "---|" * 13]
    for run in runs:
        seeds = grouped[run]
        cells = [_metric_row(run, seeds, metric, digits) for metric, _, digits in COLUMNS]
        lines.append(f"| {run} | {len(seeds)} | " + " | ".join(cells) + " |")
    return lines


def _paired(
    stage: str, baseline: str, candidate: str
) -> dict[str, Any] | None:
    grouped = _group(stage)
    if baseline not in grouped or candidate not in grouped:
        return None
    common = sorted(set(grouped[baseline]) & set(grouped[candidate]))
    if not common:
        return None
    rows = []
    for seed in common:
        base = grouped[baseline][seed]
        cand = grouped[candidate][seed]
        base_collision = _number(base.get("collision_rate"))
        cand_collision = _number(cand.get("collision_rate"))
        rows.append(
            {
                "seed": seed,
                "baseline_collision": base_collision,
                "candidate_collision": cand_collision,
                "delta_pp": (cand_collision - base_collision) * 100.0,
                "relative": (cand_collision - base_collision) / base_collision
                if base_collision > 1e-9
                else 0.0,
                "baseline_speed": _number(base.get("avg_speed")),
                "candidate_speed": _number(cand.get("avg_speed")),
                "baseline_intervention": _number(base.get("intervention_rate")),
                "candidate_intervention": _number(cand.get("intervention_rate")),
            }
        )
    return {
        "stage": stage,
        "baseline": baseline,
        "candidate": candidate,
        "rows": rows,
        "mean_delta_pp": _mean(row["delta_pp"] for row in rows),
        "mean_relative": _mean(row["relative"] for row in rows),
        "mean_baseline_collision": _mean(row["baseline_collision"] for row in rows),
        "mean_candidate_collision": _mean(row["candidate_collision"] for row in rows),
        "mean_speed_change": _mean(
            (row["candidate_speed"] - row["baseline_speed"]) / row["baseline_speed"]
            if row["baseline_speed"] > 1e-9
            else 0.0
            for row in rows
        ),
        "consistent": sum(row["delta_pp"] < 0 for row in rows),
        "seeds": len(rows),
    }


def _comparison_lines(pairs: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| 对比（候选 vs 基线） | 种子 | 基线碰撞率 | 候选碰撞率 | 绝对变化/pp | 相对变化 | 速度变化 | 碰撞下降种子数 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for pair in pairs:
        if pair is None:
            continue
        lines.append(
            f"| {pair['candidate']} vs {pair['baseline']} | {pair['seeds']} | "
            f"{pair['mean_baseline_collision']:.3f} | {pair['mean_candidate_collision']:.3f} | "
            f"{pair['mean_delta_pp']:+.1f} | {pair['mean_relative'] * 100:+.1f}% | "
            f"{pair['mean_speed_change'] * 100:+.1f}% | "
            f"{pair['consistent']}/{pair['seeds']} |"
        )
    return lines


def _per_seed_pair_lines(pairs: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| 对比 | 种子 | 基线碰撞率 | 候选碰撞率 | 相对变化 |",
        "|---|---|---|---|---|",
    ]
    for pair in pairs:
        if pair is None:
            continue
        for row in pair["rows"]:
            lines.append(
                f"| {pair['candidate']} vs {pair['baseline']} | {row['seed']} | "
                f"{row['baseline_collision']:.3f} | {row['candidate_collision']:.3f} | "
                f"{row['relative'] * 100:+.1f}% |"
            )
    return lines


def _noise_table() -> list[str]:
    rows = [
        row
        for row in _read_csv(RESULTS / "noise" / "summary.csv")
        if row.get("scope") == "overall"
    ]
    if not rows:
        return []
    lines = [
        "| 方法 | 噪声 | 碰撞率 均值±标准差 | 相对无噪声 | 平均速度 | 干预率 | 预测召回率 |",
        "|---|---|---|---|---|---|---|",
    ]
    for run in ORDER.get("noise", sorted({str(row["run"]) for row in rows})):
        run_rows = [row for row in rows if str(row["run"]) == run]
        if not run_rows:
            continue
        baseline_rows = [
            row for row in run_rows if abs(_number(row.get("noise"))) < 1e-9
        ]
        baseline_collision = _mean(
            _number(row.get("collision_rate")) for row in baseline_rows
        )
        for noise in (0.0, 0.02, 0.05, 0.1):
            level_rows = [
                row
                for row in run_rows
                if abs(_number(row.get("noise")) - noise) < 1e-9
            ]
            if not level_rows:
                continue
            collisions = [_number(row.get("collision_rate")) for row in level_rows]
            relative = (
                (_mean(collisions) - baseline_collision) / baseline_collision
                if baseline_collision > 1e-9
                else 0.0
            )
            lines.append(
                f"| {run} | {noise:.2f} | {_mean(collisions):.3f} ± {_std(collisions):.3f} | "
                f"{relative * 100:+.1f}% | "
                f"{_mean(_number(row.get('avg_speed')) for row in level_rows):.2f} | "
                f"{_mean(_number(row.get('intervention_rate')) for row in level_rows):.3f} | "
                f"{_mean(_number(row.get('prediction_recall')) for row in level_rows):.3f} |"
            )
    return lines


def _generalization_table() -> list[str]:
    rows = [
        row
        for row in _read_csv(RESULTS / "generalization" / "summary.csv")
        if row.get("scope") == "overall"
    ]
    if not rows:
        return []
    lookup: dict[tuple[str, int], dict[str, Any]] = {}
    for row in rows:
        lookup[(str(row.get("behavior", "default")), int(float(row["seed"])))] = row
    lines = [
        "| 交通行为 | 碰撞率 均值±标准差 | 相对 default | 平均速度 | 干预率 | 危险接近率 |",
        "|---|---|---|---|---|---|",
    ]
    baseline = [
        _number(row.get("collision_rate"))
        for (behavior, _), row in lookup.items()
        if behavior == "default"
    ]
    for behavior in ("default", "aggressive", "conservative"):
        behavior_rows = [row for (name, _), row in lookup.items() if name == behavior]
        if not behavior_rows:
            continue
        collisions = [_number(row.get("collision_rate")) for row in behavior_rows]
        relative = (
            (_mean(collisions) - _mean(baseline)) / _mean(baseline)
            if baseline and _mean(baseline) > 1e-9
            else 0.0
        )
        lines.append(
            f"| {behavior} | {_mean(collisions):.3f} ± {_std(collisions):.3f} | "
            f"{relative * 100:+.1f}% | "
            f"{_mean(_number(row.get('avg_speed')) for row in behavior_rows):.2f} | "
            f"{_mean(_number(row.get('intervention_rate')) for row in behavior_rows):.3f} | "
            f"{_mean(_number(row.get('dangerous_rate')) for row in behavior_rows):.3f} |"
        )
    return lines


def _sensitivity_table() -> list[str]:
    grouped = _group("sensitivity")
    if not grouped:
        return []
    default = grouped.get("sensitivity_default", {})
    default_collision = _mean(_number(row.get("collision_rate")) for row in default.values())
    default_speed = _mean(_number(row.get("avg_speed")) for row in default.values())
    lines = [
        "| 变体 | 碰撞率 均值±标准差 | 相对默认 | 平均速度 | 相对默认 | 干预率 | 筛选率 |",
        "|---|---|---|---|---|---|---|",
    ]
    for run in _ordered_runs("sensitivity", grouped):
        rows = list(grouped[run].values())
        collisions = _mean(_number(row.get("collision_rate")) for row in rows)
        speeds = _mean(_number(row.get("avg_speed")) for row in rows)
        lines.append(
            f"| {run} | {collisions:.3f} ± {_std(_number(row.get('collision_rate')) for row in rows):.3f} | "
            f"{((collisions - default_collision) / default_collision * 100) if default_collision > 1e-9 else 0:+.1f}% | "
            f"{speeds:.2f} | "
            f"{((speeds - default_speed) / default_speed * 100) if default_speed > 1e-9 else 0:+.1f}% | "
            f"{_mean(_number(row.get('intervention_rate')) for row in rows):.3f} | "
            f"{_mean(_number(row.get('screening_rate')) for row in rows):.3f} |"
        )
    return lines


def _scenario_table(stage: str) -> list[str]:
    rows = _read_csv(RESULTS / stage / "summary.csv")
    scenarios = ("normal", "brake", "cutin", "density")
    grouped: dict[tuple[str, int, str], dict[str, Any]] = {}
    for row in rows:
        scope = str(row.get("scope", ""))
        if not scope.startswith("scenario:"):
            continue
        grouped[(str(row["run"]), int(float(row["seed"])), scope.split(":", 1)[1])] = row
    if not grouped:
        return []
    runs = sorted({key[0] for key in grouped})
    lines = [
        "| 方法 | " + " | ".join(scenarios) + " |",
        "|" + "---|" * (len(scenarios) + 1),
    ]
    for run in runs:
        cells = []
        for scenario in scenarios:
            scene_rows = [row for (name, _, scene), row in grouped.items() if name == run and scene == scenario]
            if not scene_rows:
                cells.append("-")
                continue
            collision = _mean(_number(row.get("collision_rate")) for row in scene_rows)
            speed = _mean(_number(row.get("avg_speed")) for row in scene_rows)
            cells.append(f"{collision:.3f} ({speed:.1f} m/s)")
        lines.append(f"| {run} | " + " | ".join(cells) + " |")
    return lines


def _density_table(stage: str) -> list[str]:
    rows = _read_csv(RESULTS / stage / "episodes.csv")
    if not rows:
        return []
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        run = str(row.get("method") or row.get("run") or "")
        density = str(row.get("density", ""))
        if str(row.get("scenario")) == "density":
            continue
        if run and density:
            grouped.setdefault((run, density), []).append(row)
    if not grouped:
        return []
    runs = [run for run in ORDER.get(stage, []) if any(key[0] == run for key in grouped)]
    runs += sorted({key[0] for key in grouped} - set(runs))
    lines = [
        "| 方法 | 低密度 | 中密度 | 高密度 |",
        "|---|---|---|---|",
    ]
    for run in runs:
        cells = []
        for density in ("low", "mid", "high"):
            subset = grouped.get((run, density), [])
            if not subset:
                cells.append("-")
                continue
            collision = _mean(_number(row.get("collision")) for row in subset)
            speed = _mean(_number(row.get("avg_speed")) for row in subset)
            cells.append(f"{collision:.3f} / {speed:.1f} m/s (n={len(subset)})")
        lines.append(f"| {run} | " + " | ".join(cells) + " |")
    return lines


def _targets() -> dict[str, Any]:
    ablation = _group("ablation")
    if "A" not in ablation or "D" not in ablation:
        return {}
    common = sorted(set(ablation["A"]) & set(ablation["D"]))
    reductions = []
    speeds = []
    for seed in common:
        base = _number(ablation["A"][seed].get("collision_rate"))
        cand = _number(ablation["D"][seed].get("collision_rate"))
        reductions.append((base - cand) / base if base > 1e-9 else 0.0)
        base_speed = _number(ablation["A"][seed].get("avg_speed"))
        cand_speed = _number(ablation["D"][seed].get("avg_speed"))
        speeds.append((cand_speed - base_speed) / base_speed if base_speed > 1e-9 else 0.0)
    pooled_base = _mean(_number(ablation["A"][seed].get("collision_rate")) for seed in common)
    pooled_cand = _mean(_number(ablation["D"][seed].get("collision_rate")) for seed in common)
    pooled_reduction = (pooled_base - pooled_cand) / pooled_base if pooled_base > 1e-9 else 0.0
    return {
        "seeds": common,
        "per_seed_reduction": reductions,
        "mean_reduction": _mean(reductions),
        "pooled_reduction": pooled_reduction,
        "mean_speed_change": _mean(speeds),
        "collision_target_met": pooled_reduction >= 0.20,
        "speed_target_met": _mean(speeds) >= -0.10,
    }


def main() -> None:
    lines = ["# 结果分析（自动生成）", ""]
    pairs_by_stage: dict[str, list[dict[str, Any] | None]] = {}

    pairs_by_stage["ablation"] = [
        _paired("ablation", "A", "B"),
        _paired("ablation", "A", "C"),
        _paired("ablation", "A", "D"),
        _paired("ablation", "B", "D"),
        _paired("ablation", "C", "D"),
        _paired("ablation", "B", "C"),
    ]
    pairs_by_stage["threshold"] = [
        _paired("threshold", "TTC_FIXED", "MULTI_FIXED"),
        _paired("threshold", "TTC_FIXED", "MULTI_DYNAMIC"),
        _paired("threshold", "MULTI_FIXED", "MULTI_DYNAMIC"),
    ]
    pairs_by_stage["algorithm"] = [_paired("algorithm", "D_DQN", "D_DDQN")]
    pairs_by_stage["mechanism"] = [
        _paired("mechanism", "A_filter_off", "A_filter_on"),
        _paired("mechanism", "D_filter_off", "D_filter_on"),
    ]

    titles = {
        "ablation": "主消融 A/B/C/D",
        "threshold": "阈值与评分：TTC 固定 / 多因素固定 / 动态",
        "algorithm": "DQN vs Double DQN",
        "mechanism": "同策略开关筛选",
    }
    for stage in ("ablation", "threshold", "algorithm", "mechanism"):
        table = _stage_table(stage)
        if not table:
            continue
        lines += [f"## {titles[stage]}", "", *table, ""]
        lines += ["### 配对比较（各种子）", "", *_comparison_lines(pairs_by_stage[stage]), ""]
        lines += ["### 各种子明细", "", *_per_seed_pair_lines(pairs_by_stage[stage]), ""]
        scenario = _scenario_table(stage)
        if scenario:
            lines += ["### 分场景碰撞率（平均速度）", "", *scenario, ""]
        if stage == "ablation":
            density = _density_table(stage)
            if density:
                lines += ["### 分密度碰撞率（normal/brake/cutin，不含 density 场景）", "", *density, ""]

    if _generalization_table():
        lines += ["## 交通行为泛化（D）", "", *_generalization_table(), ""]
    if _noise_table():
        lines += ["## 观测噪声（A 与 D）", "", *_noise_table(), ""]
    if _stage_table("sensitivity"):
        lines += ["## 筛选参数敏感性（固定 D 策略）", "", *_sensitivity_table(), ""]

    targets = _targets()
    if targets:
        lines += [
            "## 开题预期目标核对",
            "",
            f"- 种子：{targets['seeds']}",
            f"- D 相对 A 的碰撞率下降（逐种子相对变化均值）：{targets['mean_reduction'] * 100:+.1f}%",
            f"- D 相对 A 的碰撞率下降（均值口径）：{targets['pooled_reduction'] * 100:+.1f}%",
            f"- D 相对 A 的平均速度变化：{targets['mean_speed_change'] * 100:+.1f}%",
            f"- 碰撞率相对下降 ≥20%：{'达到' if targets['collision_target_met'] else '未达到'}",
            f"- 平均速度下降 ≤10%：{'达到' if targets['speed_target_met'] else '未达到'}",
            "",
        ]

    payload = {
        "targets": targets,
        "pairs": {stage: [pair for pair in pairs if pair] for stage, pairs in pairs_by_stage.items()},
    }
    (RESULTS / "analysis.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (RESULTS / "analysis_tables.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {RESULTS / 'analysis_tables.md'}")


if __name__ == "__main__":
    main()

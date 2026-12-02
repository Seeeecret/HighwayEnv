"""Build Markdown result tables from the evaluation summary."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

PROJECT = Path(r"C:\Users\白浩然\Desktop\强化学习\期末项目")
RESULTS = PROJECT / "results"
OUT = RESULTS / "report_tables.md"

METRICS = [
    ("collision_rate", "碰撞率"),
    ("dangerous_rate", "危险接近率"),
    ("avg_speed", "平均速度"),
    ("avg_distance", "平均距离"),
    ("avg_return", "训练回报"),
    ("avg_base_return", "基础回报"),
    ("lane_changes_per_episode", "变道/回合"),
    ("screening_rate", "筛选率"),
    ("intervention_rate", "干预率"),
    ("fallback_rate", "回退率"),
    ("replacement_rate", "替换率"),
    ("prediction_precision", "预测精确率"),
    ("prediction_recall", "预测召回率"),
    ("decision_latency_ms", "决策时延/ms"),
]


def _fmt(value: Any, digits: int = 3) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "-"
    if number != number:
        return "-"
    return f"{number:.{digits}f}"


def _wilson(row: dict[str, Any]) -> str:
    return f"[{_fmt(row.get('collision_wilson_low'))}, {_fmt(row.get('collision_wilson_high'))}]"


def _overall(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if row.get("scope") == "overall"]


def _table(rows: list[dict[str, Any]], include_noise_behavior: bool = False) -> list[str]:
    header = "| 方法 | 回合 | 碰撞率 | Wilson 95% | 危险接近率 | 平均速度 | 平均距离 | 基础回报 | 变道/回合 | 筛选率 | 干预率 | 回退率 | 预测精确率 | 预测召回率 | 决策时延/ms |"
    lines = [header, "|" + "---|" * 15]
    for row in rows:
        label = str(row.get("run"))
        if include_noise_behavior:
            parts = [label]
            if row.get("noise"):
                parts.append(f"noise={row['noise']}")
            if row.get("behavior", "default") != "default":
                parts.append(str(row["behavior"]))
            label = " / ".join(parts)
        lines.append(
            "| "
            + " | ".join(
                [
                    label,
                    str(row.get("episodes", "")),
                    _fmt(row.get("collision_rate")),
                    _wilson(row),
                    _fmt(row.get("dangerous_rate")),
                    _fmt(row.get("avg_speed"), 2),
                    _fmt(row.get("avg_distance"), 1),
                    _fmt(row.get("avg_base_return"), 1),
                    _fmt(row.get("lane_changes_per_episode"), 2),
                    _fmt(row.get("screening_rate")),
                    _fmt(row.get("intervention_rate")),
                    _fmt(row.get("fallback_rate")),
                    _fmt(row.get("prediction_precision")),
                    _fmt(row.get("prediction_recall")),
                    _fmt(row.get("decision_latency_ms"), 2),
                ]
            )
            + " |"
        )
    return lines


def _compact_table(
    rows: list[dict[str, Any]],
    label_fn,
    metrics: list[tuple[str, str, int]] | None = None,
) -> list[str]:
    metrics = metrics or [
        ("collision_rate", "碰撞率", 3),
        ("dangerous_rate", "危险接近率", 3),
        ("avg_speed", "平均速度", 2),
        ("avg_base_return", "基础回报", 1),
        ("screening_rate", "筛选率", 3),
        ("intervention_rate", "干预率", 3),
        ("fallback_rate", "回退率", 3),
    ]
    header = "| 方法 | 回合 | 碰撞率 | Wilson 95% | " + " | ".join(title for _, title, _ in metrics[1:]) + " |"
    lines = [header, "|" + "---|" * (len(metrics) + 3)]
    for row in rows:
        cells = [
            str(label_fn(row)),
            str(row.get("episodes", "")),
            _fmt(row.get("collision_rate")),
            _wilson(row),
        ]
        cells.extend(_fmt(row.get(key), digits) for key, _, digits in metrics[1:])
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _compact_training_table() -> list[str]:
    path = RESULTS / "training_summary.csv"
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return []
    by_run: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_run.setdefault(str(row.get("run")), []).append(row)
    lines = [
        "| 配置 | 种子数 | 步数 | 训练耗时/min（均值） | 最终 TD loss（均值） | 末次验证（75k）碰撞率 | 末次验证（75k）速度 |",
        "|---|---|---|---|---|---|---|",
    ]
    for run in sorted(by_run):
        group = by_run[run]
        steps = {str(row.get("steps")) for row in group}
        lines.append(
            f"| {run} | {len(group)} | {'/'.join(sorted(steps))} | "
            f"{sum(float(row.get('training_time_s') or 0.0) for row in group) / len(group) / 60:,.1f} | "
            f"{sum(float(row.get('final_loss') or 0.0) for row in group) / len(group):.3f} | "
            f"{sum(float(row.get('final_validation_collision') or 0.0) for row in group) / len(group):.3f} | "
            f"{sum(float(row.get('final_validation_speed') or 0.0) for row in group) / len(group):.2f} |"
        )
    return lines


def _scenario_table(rows: list[dict[str, Any]]) -> list[str]:
    scenarios = ["normal", "brake", "cutin", "density"]
    header = "| 方法 | " + " | ".join(scenarios) + " |"
    lines = [header, "|" + "---|" * (len(scenarios) + 1)]
    by_run: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        scope = str(row.get("scope"))
        if not scope.startswith("scenario:"):
            continue
        by_run.setdefault(str(row["run"]), {})[scope.split(":", 1)[1]] = row
    for run, scopes in sorted(by_run.items()):
        cells = []
        for scenario in scenarios:
            row = scopes.get(scenario)
            cells.append(
                f"{_fmt(row.get('collision_rate'))} ({_fmt(row.get('avg_speed'), 1)} m/s)"
                if row
                else "-"
            )
        lines.append(f"| {run} | " + " | ".join(cells) + " |")
    return lines


def _comparison_table(stage: str, comparisons: list[dict[str, Any]]) -> list[str]:
    if not comparisons:
        return []
    lines = [
        f"### {stage} 对比",
        "| 对比 | 基线碰撞率 | 候选碰撞率 | 绝对变化 | 相对变化 | 基线速度 | 候选速度 | 速度变化 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in comparisons:
        if row.get("scope") != "overall":
            continue
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row.get("comparison")),
                    _fmt(row.get("collision_rate_baseline")),
                    _fmt(row.get("collision_rate_candidate")),
                    _fmt(row.get("collision_rate_delta")),
                    f"{float(row.get('collision_rate_relative', 0.0)) * 100:+.1f}%",
                    _fmt(row.get("avg_speed_baseline"), 2),
                    _fmt(row.get("avg_speed_candidate"), 2),
                    f"{float(row.get('avg_speed_relative', 0.0)) * 100:+.1f}%",
                ]
            )
            + " |"
        )
    return lines


def _training_table() -> list[str]:
    path = RESULTS / "training_summary.csv"
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return []
    lines = [
        "## 训练摘要",
        "| Run | Seed | 步数 | 训练耗时/min | 回合 | 最终 TD loss | 末次验证（75k）碰撞率 | 末次验证（75k）速度 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        minutes = float(row.get("training_time_s") or 0.0) / 60.0
        lines.append(
            f"| {row.get('run')} | {row.get('seed')} | {row.get('steps')} | {minutes:.1f} | "
            f"{row.get('episodes')} | {_fmt(row.get('final_loss'), 3)} | "
            f"{_fmt(row.get('final_validation_collision'))} | {_fmt(row.get('final_validation_speed'), 2)} |"
        )
    return lines


def main() -> None:
    summary_path = RESULTS / "experiment_summary.json"
    if not summary_path.exists():
        raise SystemExit(f"missing {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    stages = summary.get("stages", {})
    comparisons = summary.get("comparisons", {})
    lines = ["# 实验结果汇总（自动生成）", ""]
    stage_titles = {
        "ablation": "主消融实验 A/B/C/D（测试集）",
        "threshold": "固定/动态筛选对比（测试集）",
        "algorithm": "DQN / Double DQN 对比（测试集）",
        "generalization": "交通行为泛化（测试集）",
        "noise": "观测噪声鲁棒性（测试集）",
        "sensitivity": "筛选参数敏感性（固定 D 策略）",
        "mechanism": "同策略开关筛选机制实验（测试集）",
    }
    for stage in ("ablation", "threshold", "algorithm", "generalization", "noise", "sensitivity", "mechanism"):
        if stage not in stages:
            continue
        rows = stages[stage]
        lines.append(f"## {stage_titles.get(stage, stage)}")
        if stage in {"generalization", "noise", "sensitivity"}:
            lines.extend(_table(_overall(rows), include_noise_behavior=True))
        else:
            lines.extend(_table(_overall(rows)))
        if stage in {"ablation", "threshold", "algorithm", "mechanism"}:
            lines.extend(["", "### 分场景碰撞率（平均速度）", *_scenario_table(rows)])
        lines.extend(["", *_comparison_table(stage, comparisons.get(stage, []))])
        lines.append("")
    lines.extend(_training_table())
    failures = summary.get("failures") or []
    if failures:
        formatted = [
            item if isinstance(item, str) else
            f"{item.get('stage', '?')} / {item.get('run', '?')} / seed {item.get('seed', '?')}: {item.get('error', '')}"
            for item in failures
        ]
        lines.extend(["", "## 评测缺失", *[f"- {item}" for item in formatted]])
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT}")

    compact = ["# 报告精简表（自动生成）", ""]
    compact.extend(["## 训练摘要", *_compact_training_table(), ""])
    compact_titles = {
        "ablation": "主消融",
        "threshold": "筛选方式",
        "algorithm": "DQN 与 Double DQN",
        "mechanism": "同策略开关筛选",
        "generalization": "交通行为泛化",
        "noise": "观测噪声",
        "sensitivity": "筛选参数敏感性",
    }
    for stage in ("ablation", "threshold", "algorithm", "mechanism", "generalization", "noise", "sensitivity"):
        if stage not in stages:
            continue
        rows = _overall(stages[stage])
        if stage == "generalization":
            label_fn = lambda row: str(row.get("behavior", "default"))
        elif stage == "noise":
            label_fn = lambda row: f"{row.get('run')} / noise={_fmt(row.get('noise'), 2)}"
        else:
            label_fn = lambda row: str(row.get("run"))
        compact.extend([f"## {compact_titles[stage]}", *_compact_table(rows, label_fn), ""])
    (RESULTS / "report_tables_compact.md").write_text("\n".join(compact), encoding="utf-8")
    print(f"wrote {RESULTS / 'report_tables_compact.md'}")


if __name__ == "__main__":
    main()

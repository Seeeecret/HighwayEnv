"""Render compact Markdown tables for the report from the controlled analysis.

This is a reporting helper only: it reads ``results_controlled/analysis/analysis.json``
and writes ``report/_qa/controlled_tables.md``.  It does not touch the data or
the one-time evaluation cache.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PROJECT = Path(r"C:\Users\白浩然\Desktop\强化学习\期末项目")
ANALYSIS = PROJECT / "results_controlled" / "analysis" / "analysis.json"
PREDICTION = PROJECT / "results_prediction" / "analysis" / "analysis.json"
OUTPUT = PROJECT / "report" / "_qa" / "controlled_tables.md"
METHODS = ("A", "B", "C", "D_FIXED", "D_DDQN_FIXED")
FILTER_LABELS = (
    "B|none",
    "B|fixed_ttc",
    "B|fixed_multi",
    "B|dynamic_multi",
    "D_FIXED|none",
    "D_FIXED|fixed_ttc",
    "D_FIXED|fixed_multi",
    "D_FIXED|dynamic_multi",
)
FILTER_DIFFERENCES = {
    "B_fixed_multi_minus_none": "B 固定多因素−无筛选",
    "B_dynamic_minus_fixed": "B 动态−固定",
    "B_fixed_ttc_minus_multi": "B 仅TTC−固定多因素",
    "D_FIXED_fixed_multi_minus_none": "D_FIXED 固定多因素−无筛选",
    "D_FIXED_fixed_ttc_minus_none": "D_FIXED 仅TTC−无筛选",
    "D_FIXED_dynamic_minus_fixed": "D_FIXED 动态−固定",
    "D_FIXED_fixed_ttc_minus_multi": "D_FIXED 仅TTC−固定多因素",
    "D_FIXED_none_minus_B_none": "跨检查点：D无筛选−B无筛选",
}
WEIGHT_ROWS = ("frozen", "equal", "ttc_heavy", "no_rear")
MODE_CN = {
    "none": "无筛选",
    "fixed_ttc": "仅TTC",
    "fixed_multi": "固定多因素",
    "dynamic_multi": "动态多因素",
}


def cnt(value: Any) -> str:
    return f"({value}/5)" if isinstance(value, int) else "(—)"


def filter_name(label: str) -> str:
    model, _, mode = label.partition("|")
    return f"{model} / {MODE_CN.get(mode, mode)}"


EMPTY_METRIC = {
    "mean": None,
    "ci_low": None,
    "ci_high": None,
    "difference": None,
    "same_direction": "—",
    "seed_values": [],
}


def metric(item: dict[str, Any], key: str) -> dict[str, Any]:
    """Metrics of an arm that has not been evaluated yet render as em dashes."""
    if not isinstance(item, dict):
        return dict(EMPTY_METRIC)
    value = item.get(key)
    return value if isinstance(value, dict) else dict(EMPTY_METRIC)


class Arm(dict):
    """Read-only view of one arm; unknown metrics resolve to an empty interval."""

    def __missing__(self, key: str) -> dict[str, Any]:
        return dict(EMPTY_METRIC)


def arm(value: Any) -> Arm:
    return Arm(value) if isinstance(value, dict) else Arm()


def fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number != number:  # NaN
        return "—"
    return f"{number:.{digits}f}"


def ci(item: dict[str, Any], digits: int = 3) -> str:
    return f"{fmt(item['mean'], digits)} [{fmt(item['ci_low'], digits)}, {fmt(item['ci_high'], digits)}]"


def diff_ci(item: dict[str, Any], digits: int = 3) -> str:
    return (
        f"{fmt(item['difference'], digits)} "
        f"[{fmt(item['ci_low'], digits)}, {fmt(item['ci_high'], digits)}]"
    )


def main_tables(payload: dict[str, Any]) -> list[str]:
    main = payload["main"]
    lines = ["## 主消融安全与效率", "", "| 方法 | 碰撞率 [95% CI] | 危险接近率 [95% CI] | 平均速度/(m/s) [95% CI] | 基础回报 [95% CI] |", "|---|---|---|---|---|"]
    for method in METHODS:
        item = main[method]
        lines.append(
            f"| {method} | {ci(item['collision_rate'])} | {ci(item['dangerous_rate'])} | "
            f"{ci(item['avg_speed'], 2)} | {ci(item['avg_base_return'], 1)} |"
        )
    lines += ["", "## 主消融机制指标", "", "| 方法 | 筛选率 | 干预率 | 回退率 | 换道/回合 | 回合最小TTC/s |", "|---|---|---|---|---|---|"]
    for method in METHODS:
        item = main[method]
        lines.append(
            f"| {method} | {fmt(item['screening_rate']['mean'])} | {fmt(item['intervention_rate']['mean'])} | "
            f"{fmt(item['fallback_rate']['mean'])} | {fmt(item['lane_changes_per_episode']['mean'], 2)} | "
            f"{ci(item['avg_min_ttc'], 2)} |"
        )
    lines += ["", "## 相对A的变化", "", "| 方法 | 碰撞率变化 | 危险接近率变化 | 平均速度变化 |", "|---|---|---|---|"]
    for method in METHODS:
        item = payload["main_relative"][method]
        lines.append(
            f"| {method} | {item['collision_change']*100:+.1f}% | "
            f"{item['dangerous_change']*100:+.1f}% | {item['speed_change']*100:+.1f}% |"
        )
    lines += ["", "## 目标核对", "", "| 方法 | 碰撞率变化 | 平均速度变化 | 碰撞率−20% | 速度降幅≤10% | 判定 |", "|---|---|---|---|---|---|"]
    for method in ("C", "D_FIXED", "D_DDQN_FIXED"):
        item = payload["targets"][method]
        lines.append(
            f"| {method} | {item['collision_change']*100:+.1f}% | {item['speed_change']*100:+.1f}% | "
            f"{'是' if item['collision_ok'] else '否'} | {'是' if item['speed_ok'] else '否'} | {item['verdict']} |"
        )
    lines += ["", "## 逐训练种子碰撞率", "", "| 方法 | s0 | s1 | s2 | s3 | s4 | 均值 |", "|---|---|---|---|---|---|---|"]
    for method in METHODS:
        values = [payload["per_seed"][method][str(seed)]["collision_rate"]["mean"] for seed in range(5)]
        lines.append(
            f"| {method} | " + " | ".join(fmt(value) for value in values)
            + f" | {fmt(sum(values)/len(values))} |"
        )
    lines += ["", "## 主消融配对差值", "", "| 对照 | 碰撞率差值 [95% CI] | 危险接近率差值 [95% CI] | 平均速度差值/(m/s) [95% CI] |", "|---|---|---|---|"]
    contrast_labels = {
        "B_minus_A": "B−A",
        "D_FIXED_minus_C": "D_FIXED−C",
        "C_minus_A": "C−A",
        "D_FIXED_minus_B": "D_FIXED−B",
        "D_FIXED_minus_A": "D_FIXED−A",
        "D_DDQN_FIXED_minus_A": "D_DDQN_FIXED−A",
        "D_DDQN_FIXED_minus_D_FIXED": "D_DDQN_FIXED−D_FIXED",
    }
    for key, label in contrast_labels.items():
        item = payload["contrasts"][key]
        lines.append(
            f"| {label} | {diff_ci(item['collision_rate'])} {cnt(item['collision_rate']['same_direction'])} | "
            f"{diff_ci(item['dangerous_rate'])} {cnt(item['dangerous_rate']['same_direction'])} | "
            f"{diff_ci(item['avg_speed'], 2)} {cnt(item['avg_speed']['same_direction'])} |"
        )
    return lines


def filter_tables(payload: dict[str, Any]) -> list[str]:
    filtered = payload["filter"]
    lines = [
        "## 表7-8 同检查点筛选：安全与效率",
        "",
        "| 模型/筛选 | 碰撞率 [95% CI] | 危险接近率 [95% CI] | 平均速度/(m/s) [95% CI] | 换道/回合 |",
        "|---|---|---|---|---|",
    ]
    for label in FILTER_LABELS:
        item = arm(filtered.get(label))
        lines.append(
            f"| {filter_name(label)} | {ci(item['collision_rate'])} | "
            f"{ci(item['dangerous_rate'])} | {ci(item['avg_speed'], 2)} | "
            f"{fmt(item['lane_changes_per_episode']['mean'], 2)} |"
        )
    lines += [
        "",
        "## 表7-9 同检查点筛选：机制指标",
        "",
        "| 模型/筛选 | 筛选率 | 干预率 | 回退率 | 回合最小TTC/s |",
        "|---|---|---|---|---|",
    ]
    for label in FILTER_LABELS:
        item = arm(filtered.get(label))
        lines.append(
            f"| {filter_name(label)} | {fmt(item['screening_rate']['mean'])} | "
            f"{fmt(item['intervention_rate']['mean'])} | {fmt(item['fallback_rate']['mean'])} | "
            f"{ci(item['avg_min_ttc'], 2)} |"
        )
    lines += [
        "",
        "## 表7-10 筛选方式配对差值",
        "",
        "| 对照 | 碰撞率差值 [95% CI] | 危险接近率差值 [95% CI] | 平均速度差值/(m/s) [95% CI] | 干预率差值 [95% CI] |",
        "|---|---|---|---|---|",
    ]
    for key, label in FILTER_DIFFERENCES.items():
        item = arm(payload["filter_contrasts"].get(key))
        lines.append(
            f"| {label} | {diff_ci(item['collision_rate'])} {cnt(item['collision_rate']['same_direction'])} | "
            f"{diff_ci(item['dangerous_rate'])} {cnt(item['dangerous_rate']['same_direction'])} | "
            f"{diff_ci(item['avg_speed'], 2)} {cnt(item['avg_speed']['same_direction'])} | "
            f"{diff_ci(item['intervention_rate'])} {cnt(item['intervention_rate']['same_direction'])} |"
        )
    lines += [
        "",
        "## 表7-11 逐训练种子的碰撞率配对差值",
        "",
        "| 对照 | s0 | s1 | s2 | s3 | s4 | 均值 | 为正种子数 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, label in FILTER_DIFFERENCES.items():
        item = arm(payload["filter_contrasts"].get(key))["collision_rate"]
        values = item.get("seed_values") or []
        cells = " | ".join(f"{value:+.3f}" for value in values) if values else " | ".join("—" for _ in range(5))
        lines.append(
            f"| {label} | {cells} | {fmt(item['difference'])} | {item['same_direction']}/5 |"
        )
    return lines


def weights_tables(payload: dict[str, Any]) -> list[str]:
    weights = payload.get("weights") or {}
    lines = [
        "## 表7-17 风险权重敏感性（D_FIXED检查点，验证块，5种子×80回合）",
        "",
        "| 权重方案 | 碰撞率 [95% CI] | 危险接近率 [95% CI] | 平均速度/(m/s) [95% CI] | 筛选率 | 干预率 | 回退率 | 碰撞差值 vs 冻结 [95% CI] |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key in WEIGHT_ROWS:
        item = weights.get(key)
        if not item:
            lines.append(f"| {key} | — [—, —] | — [—, —] | — [—, —] | — | — | — | — |")
            continue
        name = item.get("name", key)
        diff = item.get("collision_diff_vs_frozen")
        if diff:
            cell = (
                f"{diff_ci(diff['collision_rate'])} "
                f"{cnt(diff['collision_rate']['same_direction'])}"
            )
        else:
            cell = "—"
        lines.append(
            f"| {name} | {ci(item['collision_rate'])} | {ci(item['dangerous_rate'])} | "
            f"{ci(item['avg_speed'], 2)} | {fmt(item['screening_rate']['mean'])} | "
            f"{fmt(item['intervention_rate']['mean'])} | {fmt(item['fallback_rate']['mean'])} | {cell} |"
        )
    lines += [
        "",
        "## 表7-17b 风险权重的配对差值（方案−冻结）",
        "",
        "| 权重方案 | 碰撞率差值 [95% CI] | 危险接近率差值 [95% CI] | 平均速度差值/(m/s) [95% CI] |",
        "|---|---|---|---|",
    ]
    for key in WEIGHT_ROWS:
        if key == "frozen":
            continue
        item = (payload.get("weights") or {}).get(key)
        diff = (item or {}).get("collision_diff_vs_frozen")
        if not diff:
            lines.append(f"| {(item or {}).get('name', key)} | — | — | — |")
            continue
        lines.append(
            f"| {item['name']} | {diff_ci(diff['collision_rate'])} {cnt(diff['collision_rate']['same_direction'])} | "
            f"{diff_ci(diff['dangerous_rate'])} {cnt(diff['dangerous_rate']['same_direction'])} | "
            f"{diff_ci(diff['avg_speed'], 2)} {cnt(diff['avg_speed']['same_direction'])} |"
        )
    return lines


def secondary_tables(payload: dict[str, Any]) -> list[str]:
    lines = ["## 阈值敏感性", "", "| τ0 | 碰撞率 [95% CI] | 危险接近率 [95% CI] | 平均速度/(m/s) [95% CI] | 筛选率 | 干预率 |", "|---|---|---|---|---|---|"]
    for tau in (0.25, 0.35, 0.45, 0.55, 0.65):
        item = payload["sensitivity"][f"B_tau{tau:.2f}"]
        lines.append(
            f"| {tau:.2f} | {ci(item['collision_rate'])} | {ci(item['dangerous_rate'])} | "
            f"{ci(item['avg_speed'], 2)} | {fmt(item['screening_rate']['mean'])} | "
            f"{fmt(item['intervention_rate']['mean'])} |"
        )
    lines += ["", "## 观测噪声", "", "| 方法 | σ | 碰撞率 [95% CI] | 危险接近率 [95% CI] | 平均速度/(m/s) [95% CI] | 筛选率 | 回退率 |", "|---|---|---|---|---|---|---|"]
    for method in ("B", "D_FIXED"):
        for noise in (0.00, 0.02, 0.05, 0.10):
            item = payload["noise"][f"{method}_noise{noise:.2f}"]
            lines.append(
                f"| {method} | {noise:.2f} | {ci(item['collision_rate'])} | {ci(item['dangerous_rate'])} | "
                f"{ci(item['avg_speed'], 2)} | {fmt(item['screening_rate']['mean'])} | "
                f"{fmt(item['fallback_rate']['mean'])} |"
            )
    lines += ["", "## 交通行为泛化", "", "| 方法 | 行为 | 碰撞率 [95% CI] | 危险接近率 [95% CI] | 平均速度/(m/s) [95% CI] | 换道/回合 |", "|---|---|---|---|---|---|"]
    for method in ("B", "C", "D_FIXED"):
        for behavior in ("default", "aggressive", "conservative"):
            item = payload["generalization"][f"{method}_{behavior}"]
            lines.append(
                f"| {method} | {behavior} | {ci(item['collision_rate'])} | {ci(item['dangerous_rate'])} | "
                f"{ci(item['avg_speed'], 2)} | {fmt(item['lane_changes_per_episode']['mean'], 2)} |"
            )
    return lines


def scenario_tables(payload: dict[str, Any]) -> list[str]:
    lines = [
        "## 分场景结果",
        "",
        "| 方法 | 场景 | 碰撞率 [95% CI] | 危险接近率 | 平均速度/(m/s) |",
        "|---|---|---|---|---|",
    ]
    for method in METHODS:
        for scenario in ("normal", "brake", "cutin", "density"):
            item = payload["per_scenario"][method][scenario]
            lines.append(
                f"| {method} | {scenario} | {ci(item['collision_rate'])} | "
                f"{ci(item['dangerous_rate'])} | {ci(item['avg_speed'], 2)} |"
            )
    lines += [
        "",
        "## 分密度结果",
        "",
        "| 方法 | 密度 | 碰撞率 [95% CI] | 危险接近率 | 平均速度/(m/s) |",
        "|---|---|---|---|---|",
    ]
    for method in METHODS:
        for density in ("low", "mid", "high"):
            item = payload["per_density"][method][density]
            lines.append(
                f"| {method} | {density} | {ci(item['collision_rate'])} | "
                f"{ci(item['dangerous_rate'])} | {ci(item['avg_speed'], 2)} |"
            )
    lines += [
        "",
        "## 决策时延",
        "",
        "| 方法 | 单次决策总时延/ms | 策略前向/ms | 风险计算/ms |",
        "|---|---|---|---|",
    ]
    for method in METHODS:
        item = payload["latency"][method]
        lines.append(
            f"| {method} | {ci(item['decision_latency_ms'], 3)} | "
            f"{ci(item['policy_forward_ms'], 3)} | {ci(item['risk_compute_ms'], 3)} |"
        )
    return lines


def prediction_tables() -> list[str]:
    if not PREDICTION.exists():
        return ["## 预测验证", "", "（尚未生成）"]
    payload = json.loads(PREDICTION.read_text(encoding="utf-8"))
    points = payload["points"]
    boot = payload["bootstrap"]
    labels = (
        ("overall", "全部候选动作"),
        ("front", "变道目标车道前车"),
        ("rear", "变道目标车道后车"),
        ("chosen", "仅已执行动作（旧口径）"),
    )
    lines = [
        "## 候选动作预测：排序能力",
        "",
        "| 评估对象 | 样本数 | 冲突率 | PR-AUC [95% CI] | ROC-AUC [95% CI] |",
        "|---|---|---|---|---|",
    ]
    for key, label in labels:
        point = points[key]
        item = boot[key]
        lines.append(
            f"| {label} | {point['n']} | {fmt(point['prevalence'])} | "
            f"{fmt(point['pr_auc'])} [{fmt(item['pr_auc']['ci_low'])}, {fmt(item['pr_auc']['ci_high'])}] | "
            f"{fmt(point['roc_auc'])} [{fmt(item['roc_auc']['ci_low'])}, {fmt(item['roc_auc']['ci_high'])}] |"
        )
    lines += [
        "",
        "## 候选动作预测：阈值 0.45 工作点",
        "",
        "| 评估对象 | 召回率 [95% CI] | 误报率 [95% CI] |",
        "|---|---|---|",
    ]
    for key, label in labels:
        point = points[key]
        item = boot[key]
        lines.append(
            f"| {label} | {fmt(point['recall'])} "
            f"[{fmt(item['recall']['ci_low'])}, {fmt(item['recall']['ci_high'])}] | "
            f"{fmt(point['fpr'])} [{fmt(item['fpr']['ci_low'])}, {fmt(item['fpr']['ci_high'])}] |"
        )
    score_labels = (
        ("overall_total", "总风险（全部候选）"),
        ("overall_ttc", "仅TTC（全部候选）"),
        ("overall_gap", "仅前向距离（全部候选）"),
        ("overall_ca", "CA总风险（全部候选）"),
        ("front_total", "总风险（变道前车）"),
        ("front_gap", "仅前向距离（变道前车）"),
        ("front_ttc", "仅TTC（变道前车）"),
        ("rear_total", "总风险（变道后车）"),
        ("rear_rear", "仅后向风险（变道后车）"),
    )
    lines += [
        "",
        "## 不同评分",
        "",
        "| 评分 | PR-AUC | ROC-AUC | 召回率 | 误报率 |",
        "|---|---|---|---|---|",
    ]
    for key, label in score_labels:
        item = payload["score_comparison"][key]
        lines.append(
            f"| {label} | {fmt(item['pr_auc'])} | {fmt(item['roc_auc'])} | "
            f"{fmt(item['recall'])} | {fmt(item['fpr'])} |"
        )
    lines += [
        "",
        "## 阈值权衡",
        "",
        "| 阈值 | 全部候选召回率 | 全部候选误报率 | 变道前车召回率 | 变道后车召回率 |",
        "|---|---|---|---|---|",
    ]
    for key in ("0.3", "0.45", "0.6"):
        item = payload["thresholds"][key]
        lines.append(
            f"| {key} | {fmt(item['overall']['recall'])} | {fmt(item['overall']['fpr'])} | "
            f"{fmt(item['front']['recall'])} | {fmt(item['rear']['recall'])} |"
        )
    return lines


def main() -> None:
    payload = json.loads(ANALYSIS.read_text(encoding="utf-8"))
    lines: list[str] = ["# 受控实验结果表（报告用）", ""]
    for block in (
        main_tables(payload),
        filter_tables(payload),
        weights_tables(payload),
        secondary_tables(payload),
        scenario_tables(payload),
        prediction_tables(),
    ):
        lines.extend(block)
        lines.append("")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()

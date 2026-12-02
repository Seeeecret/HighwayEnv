"""Independent candidate-action prediction validation analysis."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable

PROJECT = Path(r"C:\Users\白浩然\Desktop\强化学习\期末项目")
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

import numpy as np

from stats_utils import pr_auc, recall_fpr, roc_auc, seed_mean_t_interval, wilson

RESULTS = PROJECT / "results_prediction"
OUT = RESULTS / "analysis"
FIGURES = RESULTS / "figures"
THRESHOLD = 0.45
N_BOOT = 500
NUMERIC = {
    "model_seed",
    "episode_seed",
    "decision",
    "time",
    "action",
    "chosen_action",
    "risk",
    "risk_ttc",
    "risk_gap",
    "risk_rear",
    "risk_conflict",
    "risk_ca",
    "density_feature",
    "uncertainty",
    "label",
    "lane_change",
    "target_lane",
    "target_front_label",
    "target_rear_label",
    "branch_crash",
    "branch_min_ttc",
    "branch_min_near_gap",
    "target_front_min_gap",
    "target_front_min_ttc",
    "target_rear_min_gap",
    "target_rear_min_ttc",
}


def load_rows() -> list[dict[str, Any]]:
    path = RESULTS / "candidate_labels.csv"
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in NUMERIC:
            value = row.get(key)
            if value not in ("", None):
                try:
                    row[key] = float(value)
                except ValueError:
                    pass
    return rows


def metrics(y: np.ndarray, score: np.ndarray, threshold: float = THRESHOLD) -> dict[str, Any]:
    y = np.asarray(y, dtype=np.int64)
    score = np.asarray(score, dtype=float)
    positives = int(y.sum())
    result = {
        "n": int(y.size),
        "positives": positives,
        "prevalence": positives / y.size if y.size else float("nan"),
        "roc_auc": roc_auc(y, score),
        "pr_auc": pr_auc(y, score),
    }
    if positives and positives < y.size:
        pred = score > threshold
        recall, fpr, tp, fp, fn, tn = recall_fpr(y, pred)
        result.update(
            {
                "threshold": threshold,
                "recall": recall,
                "fpr": fpr,
                "precision": tp / (tp + fp) if tp + fp else float("nan"),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "recall_wilson_low": wilson(tp, tp + fn)[0],
                "recall_wilson_high": wilson(tp, tp + fn)[1],
                "fpr_wilson_low": wilson(fp, fp + tn)[0],
                "fpr_wilson_high": wilson(fp, fp + tn)[1],
            }
        )
    return result


def subset_arrays(
    rows: list[dict[str, Any]],
    subset: str,
    score_key: str,
) -> tuple[np.ndarray, np.ndarray]:
    if subset == "overall":
        y = np.array([int(row["label"]) for row in rows])
        score = np.array([float(row[score_key]) for row in rows])
        return y, score
    if subset == "front":
        sub = [row for row in rows if int(row["lane_change"]) == 1]
        y = np.array([int(row["target_front_label"]) for row in sub])
        score = np.array([float(row[score_key]) for row in sub])
        return y, score
    if subset == "rear":
        sub = [row for row in rows if int(row["lane_change"]) == 1]
        y = np.array([int(row["target_rear_label"]) for row in sub])
        score = np.array([float(row[score_key]) for row in sub])
        return y, score
    if subset == "chosen":
        sub = [row for row in rows if int(row["action"]) == int(row["chosen_action"])]
        y = np.array([int(row["label"]) for row in sub])
        score = np.array([float(row[score_key]) for row in sub])
        return y, score
    raise ValueError(subset)


def group_episodes(rows: list[dict[str, Any]]) -> dict[int, dict[str, list[dict[str, Any]]]]:
    grouped: dict[int, dict[str, list[dict[str, Any]]]] = {}
    for row in rows:
        seed = int(row["model_seed"])
        grouped.setdefault(seed, {}).setdefault(row["episode_id"], []).append(row)
    return grouped


def bootstrap(
    grouped: dict[int, dict[str, list[dict[str, Any]]]],
    specs: list[tuple[str, str, str]],
    n_boot: int = N_BOOT,
    scenario: str | None = None,
) -> dict[str, Any]:
    """Cluster bootstrap over training seeds and episodes.

    ``specs`` entries are (name, subset, score_key).  All metrics are computed
    from the same resampled clusters so the table is internally paired.
    """
    rng = np.random.default_rng(20261027)
    seeds = sorted(grouped)
    samples: dict[str, dict[str, list[float]]] = {
        name: {key: [] for key in ("roc_auc", "pr_auc", "recall", "fpr")}
        for name, _, _ in specs
    }
    valid = {name: 0 for name, _, _ in specs}
    for _ in range(n_boot):
        chosen_seeds = rng.integers(0, len(seeds), size=len(seeds))
        selected: list[list[dict[str, Any]]] = []
        for slot in chosen_seeds:
            seed = seeds[int(slot)]
            episodes = list(grouped[seed].values())
            if scenario is not None:
                episodes = [
                    episode for episode in episodes
                    if episode and episode[0]["scenario"] == scenario
                ]
            if not episodes:
                continue
            indices = rng.integers(0, len(episodes), size=len(episodes))
            selected.extend(episodes[int(index)] for index in indices)
        if not selected:
            continue
        merged = [row for episode in selected for row in episode]
        if not merged:
            continue
        for name, subset, score_key in specs:
            y, score = subset_arrays(merged, subset, score_key)
            if y.size == 0 or y.sum() == 0 or y.sum() == y.size:
                continue
            item = metrics(y, score)
            samples[name]["roc_auc"].append(item["roc_auc"])
            samples[name]["pr_auc"].append(item["pr_auc"])
            samples[name]["recall"].append(item["recall"])
            samples[name]["fpr"].append(item["fpr"])
            valid[name] += 1
    result: dict[str, Any] = {}
    for name, subset, score_key in specs:
        payload: dict[str, Any] = {"subset": subset, "score": score_key, "n_boot": valid[name]}
        for key, values in samples[name].items():
            if values:
                payload[key] = {
                    "mean": float(np.mean(values)),
                    "ci_low": float(np.percentile(values, 2.5)),
                    "ci_high": float(np.percentile(values, 97.5)),
                }
            else:
                payload[key] = {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
        result[name] = payload
    return result


def point_metrics_by_seed(
    rows: list[dict[str, Any]],
    specs: list[tuple[str, str, str]],
) -> dict[str, Any]:
    result: dict[str, Any] = {name: {} for name, _, _ in specs}
    for seed in sorted({int(row["model_seed"]) for row in rows}):
        seed_rows = [row for row in rows if int(row["model_seed"]) == seed]
        for name, subset, score_key in specs:
            y, score = subset_arrays(seed_rows, subset, score_key)
            result[name][str(seed)] = metrics(y, score)
    return result


def score_comparison(rows: list[dict[str, Any]]) -> dict[str, Any]:
    specs = {
        "overall_total": ("overall", "risk"),
        "overall_ttc": ("overall", "risk_ttc"),
        "overall_gap": ("overall", "risk_gap"),
        "overall_ca": ("overall", "risk_ca"),
        "front_total": ("front", "risk"),
        "front_gap": ("front", "risk_gap"),
        "front_ttc": ("front", "risk_ttc"),
        "rear_total": ("rear", "risk"),
        "rear_rear": ("rear", "risk_rear"),
    }
    result = {}
    for name, (subset, score_key) in specs.items():
        y, score = subset_arrays(rows, subset, score_key)
        result[name] = metrics(y, score)
    return result


def scenario_metrics(rows: list[dict[str, Any]], grouped) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for scenario in ("normal", "brake", "cutin", "density"):
        scenario_rows = [row for row in rows if row["scenario"] == scenario]
        item = {
            "rows": len(scenario_rows),
            "overall": metrics(*subset_arrays(scenario_rows, "overall", "risk")),
            "front": metrics(*subset_arrays(scenario_rows, "front", "risk")),
            "rear": metrics(*subset_arrays(scenario_rows, "rear", "risk")),
            "chosen": metrics(*subset_arrays(scenario_rows, "chosen", "risk")),
        }
        item["bootstrap"] = bootstrap(
            grouped,
            [
                ("overall", "overall", "risk"),
                ("front", "front", "risk"),
                ("rear", "rear", "risk"),
            ],
            n_boot=300,
            scenario=scenario,
        )
        result[scenario] = item
    return result


def fmt(value: float, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "—"
    return f"{value:.{digits}f}"


def fmt_ci(item: dict[str, float]) -> str:
    return f"{fmt(item['mean'])} [{fmt(item['ci_low'])}, {fmt(item['ci_high'])}]"


def metric_table(rows: list[dict[str, Any]]) -> str:
    specs = [
        ("overall", "全部候选动作 / 总风险"),
        ("front", "变道目标车道前车 / 总风险"),
        ("rear", "变道目标车道后车 / 总风险"),
        ("chosen", "仅已执行动作 / 总风险（对照）"),
    ]
    lines = [
        "| 评估对象 | 样本数 | 冲突率 | PR-AUC [95% CI] | ROC-AUC [95% CI] | 召回率@0.45 [95% CI] | 误报率@0.45 [95% CI] |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, description in specs:
        item = rows[name]
        y, score = subset_arrays(rows["_rows"], name, "risk")
        point = metrics(y, score)
        lines.append(
            f"| {description} | {point['n']} | {fmt(point['prevalence'])} | "
            f"{fmt(point['pr_auc'])} [{fmt(item['pr_auc']['ci_low'])}, {fmt(item['pr_auc']['ci_high'])}] | "
            f"{fmt(point['roc_auc'])} [{fmt(item['roc_auc']['ci_low'])}, {fmt(item['roc_auc']['ci_high'])}] | "
            f"{fmt(point['recall'])} [{fmt(item['recall']['ci_low'])}, {fmt(item['recall']['ci_high'])}] | "
            f"{fmt(point['fpr'])} [{fmt(item['fpr']['ci_low'])}, {fmt(item['fpr']['ci_high'])}] |"
        )
    return "\n".join(lines)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    print(f"loaded {len(rows)} candidate-action rows", flush=True)
    grouped = group_episodes(rows)
    seeds = sorted(grouped)
    print("seeds", seeds, "episodes", sum(len(item) for item in grouped.values()), flush=True)

    specs = [
        ("overall", "overall", "risk"),
        ("front", "front", "risk"),
        ("rear", "rear", "risk"),
        ("chosen", "chosen", "risk"),
    ]
    boot = bootstrap(grouped, specs)
    per_seed = point_metrics_by_seed(rows, specs)
    overall_points = {}
    for name, subset, score_key in specs:
        y, score = subset_arrays(rows, subset, score_key)
        overall_points[name] = metrics(y, score)
    score_points = score_comparison(rows)
    scenarios = scenario_metrics(rows, grouped)

    # Score distribution and threshold trade-off for the operating threshold.
    thresholds = (0.30, 0.45, 0.60)
    threshold_rows = {}
    for threshold in thresholds:
        row = {}
        for name, subset, score_key in specs:
            y, score = subset_arrays(rows, subset, score_key)
            row[name] = metrics(y, score, threshold=threshold)
        threshold_rows[str(threshold)] = row

    payload = {
        "meta": {
            "rows": len(rows),
            "episodes": sum(len(item) for item in grouped.values()),
            "model_seeds": seeds,
            "threshold": THRESHOLD,
            "label_definition": (
                "branch crash or min front TTC < 2 s or lateral-overlap gap < 5 m "
                "within a 2 s counterfactual rollout; lane-change target front: "
                "gap < 10 m or TTC < 2 s; target rear: gap < 6 m or rear TTC < 1 s"
            ),
        },
        "bootstrap": boot,
        "points": overall_points,
        "per_seed": per_seed,
        "score_comparison": score_points,
        "thresholds": threshold_rows,
        "scenarios": scenarios,
    }
    (OUT / "analysis.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    markdown = [
        "# 独立候选动作预测验证",
        "",
        f"- 候选动作标签行数：{len(rows)}；回合数：{sum(len(item) for item in grouped.values())}；模型种子：{seeds}",
        f"- 冲突标签：2 s 反事实回放中发生碰撞、同车道/目标车道 TTC < 2 s，或存在横向重叠且纵向间距 < 5 m。",
        "- 置信区间：训练种子与回合的两级聚类 bootstrap（500 次，95% 百分位）。",
        "",
        "## 主结果",
        "",
        metric_table({**boot, "_rows": rows}),
        "",
        "## 不同评分与单因子对照",
        "",
        "| 评分 | 对象 | PR-AUC | ROC-AUC | 召回率@0.45 | 误报率@0.45 |",
        "|---|---|---|---|---|---|",
    ]
    score_labels = {
        "overall_total": ("总风险", "全部候选"),
        "overall_ttc": ("仅 TTC 分量", "全部候选"),
        "overall_gap": ("仅前向距离分量", "全部候选"),
        "overall_ca": ("CA 总风险", "全部候选"),
        "front_total": ("总风险", "变道前车"),
        "front_gap": ("仅前向距离分量", "变道前车"),
        "front_ttc": ("仅 TTC 分量", "变道前车"),
        "rear_total": ("总风险", "变道后车"),
        "rear_rear": ("仅后向风险分量", "变道后车"),
    }
    for key, (score_label, target_label) in score_labels.items():
        item = score_points[key]
        markdown.append(
            f"| {score_label} | {target_label} | {fmt(item['pr_auc'])} | {fmt(item['roc_auc'])} | "
            f"{fmt(item.get('recall', float('nan')))} | {fmt(item.get('fpr', float('nan')))} |"
        )
    markdown.extend(
        [
            "",
            "## 阈值权衡（总风险）",
            "",
            "| 阈值 | 全部候选召回率 | 全部候选误报率 | 变道前车召回率 | 变道后车召回率 |",
            "|---|---|---|---|---|",
        ]
    )
    for threshold in thresholds:
        row = threshold_rows[str(threshold)]
        markdown.append(
            f"| {threshold:.2f} | {fmt(row['overall'].get('recall', float('nan')))} | "
            f"{fmt(row['overall'].get('fpr', float('nan')))} | "
            f"{fmt(row['front'].get('recall', float('nan')))} | {fmt(row['rear'].get('recall', float('nan')))} |"
        )
    markdown.extend(
        [
            "",
            "## 分场景",
            "",
            "| 场景 | 候选行数 | 冲突率 | PR-AUC | ROC-AUC | 召回率@0.45 | 误报率@0.45 | 变道前车 PR-AUC | 变道后车 PR-AUC |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for scenario, item in scenarios.items():
        markdown.append(
            f"| {scenario} | {item['rows']} | {fmt(item['overall']['prevalence'])} | "
            f"{fmt(item['overall']['pr_auc'])} | {fmt(item['overall']['roc_auc'])} | "
            f"{fmt(item['overall'].get('recall', float('nan')))} | {fmt(item['overall'].get('fpr', float('nan')))} | "
            f"{fmt(item['front']['pr_auc'])} | {fmt(item['rear']['pr_auc'])} |"
        )
    markdown.extend(
        [
            "",
            "## 逐模型种子",
            "",
            "| 种子 | 候选行数 | 冲突率 | PR-AUC | ROC-AUC | 召回率@0.45 | 误报率@0.45 |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for seed in seeds:
        seed_item = per_seed["overall"][str(seed)]
        markdown.append(
            f"| {seed} | {seed_item['n']} | {fmt(seed_item['prevalence'])} | "
            f"{fmt(seed_item['pr_auc'])} | {fmt(seed_item['roc_auc'])} | "
            f"{fmt(seed_item.get('recall', float('nan')))} | {fmt(seed_item.get('fpr', float('nan')))} |"
        )
    markdown.extend(
        [
            "",
            "## 说明",
            "",
            "- 候选动作来自固定、无筛选的 B 策略状态分布；每个状态枚举道路合法动作全集。",
            "- 标签与评分相互独立：评分只使用当前带噪观测，标签来自环境的 2 s 反事实回放。",
            "- 表中的“仅已执行动作”复现旧口径，用于说明选择偏差；主结论使用全部候选动作。",
            "- 阈值 0.45 是评测前设定的固定多因素阈值，未用本验证集调参。",
            "",
        ]
    )
    (OUT / "analysis.md").write_text("\n".join(markdown), encoding="utf-8")

    try:
        plot_curves(rows, FIGURES / "prediction_roc_pr.png")
        plot_scores(rows, FIGURES / "prediction_score_distribution.png")
        print("wrote figures", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"figure generation failed: {exc!r}", flush=True)
    print("wrote", OUT / "analysis.json", flush=True)


def plot_curves(rows: list[dict[str, Any]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    specs = [
        ("overall", "All candidates", "overall"),
        ("front", "Lane-change front", "front"),
        ("rear", "Lane-change rear", "rear"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    colors = {"overall": "#1f4e79", "front": "#c0504d", "rear": "#4f81bd"}
    for name, label, subset in specs:
        y, score = subset_arrays(rows, subset, "risk")
        if y.sum() == 0 or y.sum() == y.size:
            continue
        order = np.argsort(-score, kind="mergesort")
        y_sorted = y[order]
        score_sorted = score[order]
        tp = np.cumsum(y_sorted)
        fp = np.cumsum(1 - y_sorted)
        tpr = tp / tp[-1]
        fpr = fp / fp[-1]
        precision = tp / np.maximum(tp + fp, 1)
        axes[0].plot(fpr, tpr, label=label, color=colors[name])
        axes[1].plot(tpr, precision, label=label, color=colors[name])
    axes[0].plot([0, 1], [0, 1], "--", color="gray", linewidth=0.8)
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-recall")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_scores(rows: list[dict[str, Any]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    specs = [("overall", "All candidates", "overall"), ("front", "Lane-change front", "front"), ("rear", "Lane-change rear", "rear")]
    for axis, (name, label, subset) in zip(axes, specs):
        y, score = subset_arrays(rows, subset, "risk")
        bins = np.linspace(0, 1, 31)
        axis.hist(score[y == 0], bins=bins, alpha=0.55, label="no conflict", color="#7f7f7f", density=True)
        axis.hist(score[y == 1], bins=bins, alpha=0.55, label="conflict", color="#c0504d", density=True)
        axis.set_title(label)
        axis.set_xlabel("Predicted risk")
        axis.set_ylabel("Density")
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()

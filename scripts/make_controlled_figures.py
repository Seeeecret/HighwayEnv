"""Generate report figures for the controlled experiments.

Consumes:
  * runs_controlled/<METHOD>/seed_<s>/{episodes.jsonl,train_log.csv}
  * results_controlled/analysis/analysis.json
  * results_prediction/analysis/analysis.json

Writes result figures under results_controlled/figures/.  Every panel states
what the error bars represent; no figure silently mixes seeds and episodes.
"""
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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 160
plt.rcParams["font.size"] = 9.5
plt.rcParams["axes.titlesize"] = 10.5
plt.rcParams["axes.labelsize"] = 9.5

RUNS = PROJECT / "runs_controlled"
ANALYSIS = PROJECT / "results_controlled" / "analysis" / "analysis.json"
PREDICTION = PROJECT / "results_prediction" / "analysis" / "analysis.json"
OUT = PROJECT / "results_controlled" / "figures"

METHODS = ("A", "B", "C", "D_FIXED", "D_DDQN_FIXED")
METHOD_LABELS = {
    "A": "A 基础 DQN",
    "B": "B 风险奖励",
    "C": "C 固定筛选",
    "D_FIXED": "D 风险+固定筛选",
    "D_DDQN_FIXED": "D_DDQN 风险+固定筛选",
}
# Axis ticks must match the arm names used in the report tables.  "D_FIXED"
# cannot be shortened to "D": the 开题's D is the dynamic-screening method,
# which was never trained, so a bare "D" would name a different arm.
SHORT_LABELS = {
    "A": "A",
    "B": "B",
    "C": "C",
    "D_FIXED": "D_FIXED",
    "D_DDQN_FIXED": "D_DDQN",
}
COLORS = {
    "A": "#4C72B0",
    "B": "#DD8452",
    "C": "#55A868",
    "D_FIXED": "#C44E52",
    "D_DDQN_FIXED": "#8172B3",
}
FILTER_LABELS = {
    "B|none": "B 无筛选",
    "B|fixed_ttc": "B 仅TTC",
    "B|fixed_multi": "B 固定多因素",
    "B|dynamic_multi": "B 动态多因素",
    "D_FIXED|none": "D 无筛选",
    "D_FIXED|fixed_ttc": "D 仅TTC",
    "D_FIXED|fixed_multi": "D 固定多因素",
    "D_FIXED|dynamic_multi": "D 动态多因素",
}
FILTER_COLORS = [
    "#9E9E9E",  # B none
    "#DD8452",  # B fixed_ttc
    "#4C72B0",  # B fixed_multi
    "#55A868",  # B dynamic_multi
    "#B0B0B0",  # D_FIXED none
    "#E8A87C",  # D_FIXED fixed_ttc
    "#C44E52",  # D_FIXED fixed_multi
    "#8172B3",  # D_FIXED dynamic_multi
]


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def number(value: Any, default: float = float("nan")) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def smooth(values: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth each seed first, then average across seeds."""
    episodes = values.shape[1]
    window = max(1, min(window, episodes))
    kernel = np.ones(window) / window
    smoothed = np.stack([np.convolve(row, kernel, mode="valid") for row in values])
    return (
        np.arange(window, episodes + 1, dtype=float),
        smoothed.mean(axis=0),
        smoothed.std(axis=0),
    )


def rolling_median(values: np.ndarray, window: int) -> np.ndarray:
    window = max(1, min(window, len(values)))
    pad = window // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    return np.array([np.median(padded[index : index + window]) for index in range(len(values))])


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


def seed_scatter(axis, x: float, item: dict[str, Any], color: str) -> None:
    values = item.get("seed_values") or []
    if not values:
        return
    offsets = np.linspace(-0.12, 0.12, len(values))
    axis.scatter(
        x + offsets,
        values,
        s=14,
        color=color,
        alpha=0.55,
        edgecolor="white",
        linewidth=0.4,
        zorder=3,
    )


def error_pair(item: dict[str, Any]) -> tuple[float, float]:
    mean = number(item.get("mean"))
    low = number(item.get("ci_low"), mean)
    high = number(item.get("ci_high"), mean)
    return max(0.0, mean - low), max(0.0, high - mean)


def training_curves() -> None:
    runs = [method for method in METHODS if (RUNS / method).exists()]
    fig, axes = plt.subplots(3, 1, figsize=(8.8, 8.4), sharex=False)
    for method in runs:
        returns, collisions, losses = [], [], []
        for seed_dir in sorted((RUNS / method).glob("seed_*")):
            episodes = read_jsonl(seed_dir / "episodes.jsonl")
            if episodes:
                returns.append(np.array([number(row.get("return")) for row in episodes]))
                collisions.append(np.array([number(row.get("collision")) for row in episodes]))
            log = read_csv(seed_dir / "train_log.csv")
            if log:
                steps = np.array([number(row["step"]) for row in log])
                loss = np.array([number(row["loss"]) for row in log])
                losses.append((steps, loss))
        color = COLORS[method]
        if returns:
            length = min(len(row) for row in returns)
            return_array = np.stack([row[:length] for row in returns])
            collision_array = np.stack([row[:length] for row in collisions])
            for axis, values, title in (
                (axes[0], return_array, "回合回报"),
                (axes[1], collision_array, "碰撞率"),
            ):
                x, mean, std = smooth(values, 25)
                axis.plot(x, mean, color=color, linewidth=1.6, label=METHOD_LABELS[method])
                if len(return_array) > 1:
                    axis.fill_between(x, mean - std, mean + std, color=color, alpha=0.13, linewidth=0)
                axis.set_title(f"{title}（25 回合滑动平均）", fontsize=10)
                axis.set_xlabel("训练回合")
                axis.set_ylabel(title)
        if losses:
            common = sorted(set.intersection(*[set(steps.astype(int)) for steps, _ in losses]))
            common = [step for step in common if step % 1000 == 0]
            if len(common) >= 5:
                x = np.array(common, dtype=float)
                curves = []
                for steps, values in losses:
                    lookup = {int(step): value for step, value in zip(steps, values)}
                    curves.append(np.array([lookup[int(step)] for step in common]))
                curves = np.stack(curves)
                window = min(9, max(3, len(x) // 12))
                smoothed = np.stack([rolling_median(row, window) for row in curves])
                axes[2].plot(x, np.median(smoothed, axis=0), color=color, linewidth=1.6, label=METHOD_LABELS[method])
                if len(curves) > 1:
                    low, high = np.percentile(smoothed, [25, 75], axis=0)
                    axes[2].fill_between(x, np.maximum(low, 0.02), high, color=color, alpha=0.11, linewidth=0)
        axes[1].set_ylim(-0.02, 1.02)
        axes[2].set_yscale("log")
        axes[2].set_ylim(0.02, 200.0)
        axes[2].set_title("TD 损失（9 点滚动中位数）")
        axes[2].set_xlabel("训练步数")
        axes[2].set_ylabel("TD 损失")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend(fontsize=7.5, loc="best")
    fig.suptitle("受控训练：5 个训练种子，100k 步固定预算（阴影为种子间 ±1 标准差或四分位距）", fontsize=11)
    save(fig, "training_curves.png")


def main_bars(main: dict[str, Any]) -> None:
    metrics = (
        ("collision_rate", "碰撞率"),
        ("avg_speed", "平均速度 / (m/s)"),
        ("dangerous_rate", "危险接近率"),
        ("avg_min_ttc", "回合最小 TTC / s"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 7.0))
    positions = np.arange(len(METHODS))
    for axis, (metric, label) in zip(axes.ravel(), metrics):
        items = [main[method][metric] for method in METHODS]
        means = [number(item["mean"]) for item in items]
        lows = [error_pair(item)[0] for item in items]
        highs = [error_pair(item)[1] for item in items]
        axis.bar(
            positions,
            means,
            yerr=[lows, highs],
            capsize=4,
            color=[COLORS[method] for method in METHODS],
            alpha=0.85,
        )
        for position, item, method in zip(positions, items, METHODS):
            seed_scatter(axis, position, item, COLORS[method])
        axis.set_xticks(positions)
        axis.set_xticklabels([SHORT_LABELS[method] for method in METHODS])
        axis.set_title(label)
        axis.grid(axis="y", alpha=0.25)
    axes[0, 0].set_ylim(0, max(0.6, axes[0, 0].get_ylim()[1]))
    axes[1, 1].set_ylim(0, max(1.0, axes[1, 1].get_ylim()[1]))
    fig.suptitle("主消融：最终测试块 3000–3199，5 个训练种子 × 200 回合（误差条为 95% 两级聚类 bootstrap）")
    save(fig, "main_bars.png")


def main_pareto(main: dict[str, Any]) -> None:
    fig, axis = plt.subplots(figsize=(6.6, 4.8))
    for method in METHODS:
        item_speed = main[method]["avg_speed"]
        item_collision = main[method]["collision_rate"]
        x = number(item_speed["mean"])
        y = number(item_collision["mean"])
        x_low, x_high = error_pair(item_speed)
        y_low, y_high = error_pair(item_collision)
        axis.errorbar(
            x,
            y,
            xerr=[[x_low], [x_high]],
            yerr=[[y_low], [y_high]],
            marker="o",
            markersize=7,
            capsize=4,
            color=COLORS[method],
            label=METHOD_LABELS[method],
        )
        axis.annotate(
            SHORT_LABELS[method],
            (x, y),
            textcoords="offset points",
            xytext=(8, 6),
            fontsize=9,
            color=COLORS[method],
        )
    axis.set_xlabel("平均速度 / (m/s)")
    axis.set_ylabel("碰撞率")
    axis.set_title("碰撞率—速度权衡（误差条为 95% 聚类 bootstrap）")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8, loc="best")
    save(fig, "main_pareto.png")


def filter_bars(filtered: dict[str, Any]) -> None:
    labels = list(FILTER_LABELS)
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.6))
    positions = np.arange(len(labels))
    for axis, metric, title in (
        (axes[0], "collision_rate", "碰撞率"),
        (axes[1], "avg_speed", "平均速度 / (m/s)"),
    ):
        items = [filtered.get(label, {}).get(metric, {}) for label in labels]
        means = [number(item.get("mean")) for item in items]
        lows = [error_pair(item)[0] for item in items]
        highs = [error_pair(item)[1] for item in items]
        axis.bar(positions, means, yerr=[lows, highs], capsize=3, color=FILTER_COLORS, alpha=0.85)
        for position, item, color in zip(positions, items, FILTER_COLORS):
            seed_scatter(axis, position, item, color)
        axis.set_xticks(positions)
        axis.set_xticklabels([FILTER_LABELS[label].replace(" ", "\n", 1) for label in labels], fontsize=8)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylim(0, max(0.6, axes[0].get_ylim()[1]))
    fig.suptitle("同一检查点切换筛选方式：模型、奖励、种子与预算完全一致（5 种子 × 200 回合）")
    save(fig, "filter_bars.png")


def filter_differences(contrasts: dict[str, Any]) -> None:
    specs = (
        ("B_dynamic_minus_fixed", "B：动态−固定", "#4C72B0"),
        ("D_FIXED_dynamic_minus_fixed", "D：动态−固定", "#C44E52"),
        ("B_fixed_multi_minus_none", "B：固定多因素−无筛选", "#55A868"),
        ("D_FIXED_fixed_multi_minus_none", "D：固定多因素−无筛选", "#8172B3"),
    )
    metrics = (
        ("collision_rate", "碰撞率"),
        ("dangerous_rate", "危险接近率"),
        ("avg_speed", "平均速度"),
        ("intervention_rate", "干预率"),
    )
    fig, axis = plt.subplots(figsize=(7.6, 4.6))
    height = 0.19
    y_positions = np.arange(len(metrics))
    offsets = (
        -1.5 * height,
        -0.5 * height,
        0.5 * height,
        1.5 * height,
    )[: len(specs)]
    for offset, (key, label, color) in zip(offsets, specs):
        item = contrasts.get(key)
        if not item:
            continue
        values, errors_low, errors_high = [], [], []
        for metric, _ in metrics:
            entry = item.get(metric) or {}
            value = number(entry.get("difference"))
            values.append(value)
            errors_low.append(max(0.0, value - number(entry.get("ci_low"), value)))
            errors_high.append(max(0.0, number(entry.get("ci_high"), value) - value))
        axis.errorbar(
            values,
            y_positions + offset,
            xerr=[errors_low, errors_high],
            fmt="o",
            markersize=5,
            capsize=3,
            color=color,
            label=label,
        )
    axis.axvline(0.0, color="black", linewidth=0.9, linestyle="--")
    axis.set_yticks(y_positions)
    axis.set_yticklabels([label for _, label in metrics])
    axis.invert_yaxis()
    axis.set_xlabel("配对差值（左−右），95% 聚类 bootstrap")
    axis.set_title("筛选方式的配对差值（负值表示前者更低）")
    axis.grid(axis="x", alpha=0.25)
    axis.legend(fontsize=8)
    save(fig, "filter_differences.png")


def scenario_heatmap(per_scenario: dict[str, Any]) -> None:
    scenarios = ("normal", "brake", "cutin", "density")
    values = np.array(
        [
            [number(per_scenario[method][scenario]["collision_rate"]["mean"]) for scenario in scenarios]
            for method in METHODS
        ]
    )
    fig, axis = plt.subplots(figsize=(6.8, 4.2))
    image = axis.imshow(values, cmap="YlOrRd", vmin=0.0, vmax=max(0.001, np.nanmax(values)))
    axis.set_xticks(range(len(scenarios)), scenarios)
    axis.set_yticks(range(len(METHODS)), [SHORT_LABELS[method] for method in METHODS])
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            axis.text(
                column,
                row,
                f"{values[row, column]:.3f}",
                ha="center",
                va="center",
                fontsize=9,
                color="black" if values[row, column] < 0.55 * np.nanmax(values) else "white",
            )
    # No rotated colourbar label: matplotlib stacks CJK glyphs on a 90-degree
    # rotation and they overlap.  The title already states the quantity.
    fig.colorbar(image, ax=axis)
    axis.set_title("最终测试块分场景碰撞率（5 种子合并）")
    save(fig, "scenario_heatmap.png")


def sensitivity_curves(sensitivity: dict[str, Any]) -> None:
    taus = (0.25, 0.35, 0.45, 0.55, 0.65)
    fig, axis = plt.subplots(figsize=(6.8, 4.3))
    collision = [sensitivity[f"B_tau{tau:.2f}"]["collision_rate"] for tau in taus]
    intervention = [sensitivity[f"B_tau{tau:.2f}"]["intervention_rate"] for tau in taus]
    x = np.array(taus)
    y = np.array([number(item["mean"]) for item in collision])
    low = np.array([error_pair(item)[0] for item in collision])
    high = np.array([error_pair(item)[1] for item in collision])
    axis.errorbar(x, y, yerr=[low, high], marker="o", capsize=4, color="#C44E52", label="碰撞率")
    axis.set_xlabel("固定多因素阈值 τ0")
    axis.set_ylabel("碰撞率", color="#C44E52")
    axis.tick_params(axis="y", labelcolor="#C44E52")
    axis.grid(alpha=0.25)
    second = axis.twinx()
    second.plot(x, [number(item["mean"]) for item in intervention], marker="s", color="#4C72B0", label="干预率")
    second.set_ylabel("干预率", color="#4C72B0")
    second.tick_params(axis="y", labelcolor="#4C72B0")
    axis.set_title("阈值敏感性（验证块 1000–1999，B 模型，5 种子 × 80 回合）")
    handles = [
        Line2D([], [], color="#C44E52", marker="o", label="碰撞率（左轴）"),
        Line2D([], [], color="#4C72B0", marker="s", label="干预率（右轴）"),
    ]
    axis.legend(handles=handles, fontsize=8, loc="best")
    save(fig, "sensitivity_curves.png")


def noise_curves(noise: dict[str, Any]) -> None:
    sigmas = (0.00, 0.02, 0.05, 0.10)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.3))
    for method, color in (("B", "#4C72B0"), ("D_FIXED", "#C44E52")):
        for axis, metric, title in (
            (axes[0], "collision_rate", "碰撞率"),
            (axes[1], "avg_speed", "平均速度 / (m/s)"),
        ):
            items = [noise[f"{method}_noise{sigma:.2f}"][metric] for sigma in sigmas]
            means = [number(item["mean"]) for item in items]
            lows = [error_pair(item)[0] for item in items]
            highs = [error_pair(item)[1] for item in items]
            axis.errorbar(
                sigmas,
                means,
                yerr=[lows, highs],
                marker="o",
                capsize=3,
                color=color,
                label=METHOD_LABELS[method],
            )
            axis.set_xlabel("观测噪声 σ")
            axis.set_ylabel(title)
            axis.set_title(title)
            axis.grid(alpha=0.25)
            axis.legend(fontsize=8)
    fig.suptitle("观测噪声下的退化（验证块，5 种子 × 80 回合，误差条为 95% 聚类 bootstrap）")
    save(fig, "noise_curves.png")


def generalization_bars(generalization: dict[str, Any]) -> None:
    behaviors = ("default", "aggressive", "conservative")
    methods = ("B", "C", "D_FIXED")
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.4))
    width = 0.26
    positions = np.arange(len(behaviors))
    for axis, metric, title in (
        (axes[0], "collision_rate", "碰撞率"),
        (axes[1], "avg_speed", "平均速度 / (m/s)"),
    ):
        for index, method in enumerate(methods):
            items = [generalization[f"{method}_{behavior}"][metric] for behavior in behaviors]
            means = [number(item["mean"]) for item in items]
            lows = [error_pair(item)[0] for item in items]
            highs = [error_pair(item)[1] for item in items]
            axis.bar(
                positions + (index - 1) * width,
                means,
                width=width,
                yerr=[lows, highs],
                capsize=2,
                color=COLORS[method],
                alpha=0.85,
                label=METHOD_LABELS[method],
            )
        axis.set_xticks(positions)
        axis.set_xticklabels(behaviors)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
        axis.legend(fontsize=8)
    axes[0].set_ylim(0, max(0.6, axes[0].get_ylim()[1]))
    fig.suptitle("交通行为分布偏移（验证块，5 种子 × 80 回合）")
    save(fig, "generalization_bars.png")


def weights_bars(weights: dict[str, Any]) -> None:
    """Risk-weight sensitivity on the frozen D_FIXED checkpoint (validation block).

    Only the four risk components' weights change; the policy, reward, τ0 and
    test episodes are identical, so the panels read as "same policy, different
    risk score".
    """
    order = ("frozen", "equal", "ttc_heavy", "no_rear")
    names = {
        "frozen": "冻结\n(0.4,0.2,0.2,0.2)",
        "equal": "等权\n(0.25×4)",
        "ttc_heavy": "TTC主导\n(0.7,0.1,0.1,0.1)",
        "no_rear": "去后向\n(0.5,0.2,0.0,0.3)",
    }
    colors = ("#C44E52", "#4C72B0", "#DD8452", "#55A868")
    present = [key for key in order if key in weights]
    if len(present) < 2:
        print("weights arms missing; skipped weight figure")
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.5))
    positions = np.arange(len(present))
    collision = [weights[key].get("collision_rate", {}) for key in present]
    lows = [error_pair(item)[0] for item in collision]
    highs = [error_pair(item)[1] for item in collision]
    axes[0].bar(
        positions,
        [number(item.get("mean")) for item in collision],
        yerr=[lows, highs],
        capsize=3,
        color=[colors[order.index(key)] for key in present],
        alpha=0.85,
    )
    for position, key in zip(positions, present):
        seed_scatter(axes[0], position, weights[key].get("collision_rate", {}), "black")
    axes[0].set_xticks(positions)
    axes[0].set_xticklabels([names[key] for key in present], fontsize=8)
    axes[0].set_title("碰撞率")
    axes[0].set_ylabel("碰撞率")
    axes[0].grid(axis="y", alpha=0.25)

    second = [
        key
        for key in present
        if key != "frozen" and isinstance(weights[key].get("collision_diff_vs_frozen"), dict)
    ]
    if not second:
        axes[1].text(0.5, 0.5, "配对差值尚未生成", ha="center", va="center", transform=axes[1].transAxes)
    else:
        for metric, marker, color, title in (
            ("collision_rate", "o", "#C44E52", "碰撞率"),
            ("dangerous_rate", "s", "#4C72B0", "危险接近率"),
        ):
            items = [weights[key]["collision_diff_vs_frozen"][metric] for key in second]
            values = np.array([number(item.get("difference")) for item in items])
            errors = np.array(
                [
                    (
                        max(0.0, number(item.get("difference")) - number(item.get("ci_low"))),
                        max(0.0, number(item.get("ci_high")) - number(item.get("difference"))),
                    )
                    for item in items
                ]
            )
            x = np.arange(len(second)) + (0.12 if marker == "s" else -0.12)
            axes[1].errorbar(
                x,
                values,
                yerr=[errors[:, 0], errors[:, 1]],
                marker=marker,
                linestyle="none",
                capsize=3,
                color=color,
                label=title,
            )
        axes[1].legend(fontsize=8)
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_xticks(np.arange(len(second)))
    axes[1].set_xticklabels([names[key].replace("\n", " ") for key in second], fontsize=8, rotation=12)
    axes[1].set_title("相对冻结权重的配对差值")
    axes[1].set_ylabel("差值（方案 − 冻结）")
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle(
        "风险权重敏感性：同一D_FIXED检查点、τ0=0.45、fixed_multi筛选，只改四个风险分量的权重"
        "（验证块，5 种子 × 80 回合；误差为 95% 聚类 bootstrap，散点为逐种子值）"
    )
    save(fig, "weight_sensitivity.png")


def prediction_figures(payload: dict[str, Any]) -> None:
    thresholds = payload.get("thresholds", {})
    if thresholds:
        fig, axis = plt.subplots(figsize=(6.8, 4.2))
        keys = ("0.3", "0.45", "0.6")
        subsets = (("overall", "全部候选", "#1f4e79"), ("front", "变道前车", "#c0504d"), ("rear", "变道后车", "#4f81bd"))
        x = np.arange(len(keys))
        width = 0.25
        for index, (subset, label, color) in enumerate(subsets):
            recall = [number(thresholds[key][subset].get("recall")) for key in keys]
            axis.bar(x + (index - 1) * width, recall, width=width, color=color, alpha=0.85, label=label)
        axis.set_xticks(x, [f"τ={key}" for key in keys])
        axis.set_ylabel("召回率")
        axis.set_ylim(0, 1.0)
        axis.set_title("预测召回率随操作阈值的变化（全候选与变道目标）")
        axis.grid(axis="y", alpha=0.25)
        axis.legend(fontsize=8)
        save(fig, "prediction_threshold.png")

    scores = payload.get("score_comparison", {})
    if scores:
        order = [
            ("overall_total", "总风险"),
            ("overall_ttc", "仅TTC"),
            ("overall_gap", "仅前向距离"),
            ("overall_ca", "CA 总风险"),
        ]
        fig, axis = plt.subplots(figsize=(7.0, 4.0))
        positions = np.arange(len(order))
        pr = [number(scores[key].get("pr_auc")) for key, _ in order]
        roc = [number(scores[key].get("roc_auc")) for key, _ in order]
        width = 0.36
        axis.bar(positions - width / 2, pr, width=width, label="PR-AUC", color="#C44E52", alpha=0.85)
        axis.bar(positions + width / 2, roc, width=width, label="ROC-AUC", color="#4C72B0", alpha=0.85)
        axis.set_xticks(positions, [label for _, label in order], fontsize=8)
        axis.set_ylim(0, 1.0)
        axis.set_title("候选动作总风险的评分消融")
        axis.grid(axis="y", alpha=0.25)
        axis.legend(fontsize=8)
        save(fig, "prediction_score_comparison.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if not ANALYSIS.exists():
        raise SystemExit(f"missing {ANALYSIS}; run scripts/analyze_controlled.py first")
    payload = read_json(ANALYSIS)
    training_curves()
    main_bars(payload["main"])
    main_pareto(payload["main"])
    filter_bars(payload["filter"])
    filter_differences(payload["filter_contrasts"])
    scenario_heatmap(payload["per_scenario"])
    sensitivity_curves(payload["sensitivity"])
    noise_curves(payload["noise"])
    generalization_bars(payload["generalization"])
    weights_bars(payload.get("weights", {}))
    if PREDICTION.exists():
        prediction_figures(read_json(PREDICTION))
    else:
        print("prediction analysis missing; skipped prediction figures")
    print("done")


if __name__ == "__main__":
    main()

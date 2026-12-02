"""Generate report-ready figures from evaluation aggregates and training logs."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT = Path(r"C:\Users\白浩然\Desktop\强化学习\期末项目")
RESULTS = PROJECT / "results"
RUNS = PROJECT / "runs"
OUT = RESULTS / "report_figures"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 140
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]


def _read(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _num(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _overall(stage: str) -> dict[str, dict[str, Any]]:
    return {
        row["run"]: row
        for row in _read(RESULTS / stage / "aggregate.csv")
        if row.get("scope") == "overall"
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _smooth(values: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # values has shape (seeds, episodes); smooth each seed first so the band
    # reflects between-seed variation rather than within-seed episode noise.
    n_episodes = values.shape[1]
    window = max(1, min(window, n_episodes))
    kernel = np.ones(window) / window
    smoothed = np.stack(
        [np.convolve(seed_values, kernel, mode="valid") for seed_values in values]
    )
    return (
        np.arange(window, n_episodes + 1, dtype=float),
        smoothed.mean(axis=0),
        smoothed.std(axis=0),
    )


def _rolling_median(values: np.ndarray, window: int) -> np.ndarray:
    window = max(1, min(window, len(values)))
    pad = window // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    return np.array([np.median(padded[i : i + window]) for i in range(len(values))])


def training_curves() -> None:
    runs = [run for run in ("A", "B", "C", "D", "D_DDQN") if (RUNS / run).exists()]
    if not runs:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for index, run in enumerate(runs):
        episode_series = []
        loss_series = []
        for seed_dir in sorted((RUNS / run).glob("seed_*")):
            episodes = _read_jsonl(seed_dir / "episodes.jsonl")
            if episodes:
                episode_series.append(
                    (
                        np.array([_num(row.get("return")) for row in episodes]),
                        np.array([_num(row.get("collision")) for row in episodes]),
                    )
                )
            log_rows = _read(seed_dir / "train_log.csv")
            if log_rows:
                loss_series.append(
                    (
                        np.array([_num(row["step"]) for row in log_rows]),
                        np.array([_num(row["loss"]) for row in log_rows]),
                    )
                )
        color = COLORS[index % len(COLORS)]
        if episode_series:
            length = min(len(returns) for returns, _ in episode_series)
            returns = np.stack([returns[:length] for returns, _ in episode_series])
            collisions = np.stack([collisions[:length] for _, collisions in episode_series])
            for axis, values, title, ylabel in (
                (axes[0], returns, "回合回报", "回合回报"),
                (axes[1], collisions, "碰撞率", "碰撞率"),
            ):
                x, mean, std = _smooth(values, 25)
                axis.plot(x, mean, color=color, label=run)
                if len(episode_series) > 1:
                    axis.fill_between(x, mean - std, mean + std, color=color, alpha=0.15)
                axis.set_title(f"{title}（25 回合滑动平均）")
                axis.set_xlabel("训练回合")
                axis.set_ylabel(ylabel)
        if loss_series:
            common = sorted(
                set.intersection(*[set(steps.astype(int)) for steps, _ in loss_series])
            )
            common = [step for step in common if step % 1000 == 0]
            if common:
                x = np.array(common, dtype=float)
                losses = np.stack(
                    [
                        np.array([values[np.where(steps == step)[0][0]] for step in common])
                        for steps, values in loss_series
                    ]
                )
                window = min(9, max(1, len(x) // 10))
                smoothed = np.stack([_rolling_median(values, window) for values in losses])
                center = np.median(smoothed, axis=0)
                low, high = np.percentile(smoothed, [25, 75], axis=0)
                axes[2].plot(x, center, color=color, label=run)
                if len(loss_series) > 1:
                    axes[2].fill_between(
                        x, np.maximum(low, 0.1), high, color=color, alpha=0.12
                    )
                axes[2].set_yscale("log")
                axes[2].set_ylim(0.1, 100.0)
                axes[2].set_title("TD 损失（9 点滚动中位数）")
                axes[2].set_xlabel("训练步数")
                axes[2].set_ylabel("TD 损失")
    axes[1].set_ylim(0.0, 1.0)
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "training_curves.png")
    plt.close(fig)


def ablation_pareto() -> None:
    rows = _overall("ablation")
    if not rows:
        return
    fig, axis = plt.subplots(figsize=(6.2, 4.6))
    for index, run in enumerate(("A", "B", "C", "D")):
        row = rows.get(run)
        if not row:
            continue
        axis.errorbar(
            _num(row["avg_speed"]), _num(row["collision_rate"]),
            xerr=_num(row.get("avg_speed_std")), yerr=_num(row.get("collision_rate_std")),
            marker="o", capsize=4, color=COLORS[index], label=run,
        )
        axis.annotate(run, (_num(row["avg_speed"]), _num(row["collision_rate"])),
                      textcoords="offset points", xytext=(6, 6))
    axis.set_xlabel("平均速度 / (m/s)")
    axis.set_ylabel("碰撞率")
    axis.set_title("消融实验：碰撞率—速度权衡")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(OUT / "ablation_pareto.png")
    plt.close(fig)


def ablation_bars() -> None:
    rows = _overall("ablation")
    if not rows:
        return
    metrics = [
        ("collision_rate", "碰撞率"),
        ("avg_speed", "平均速度 / (m/s)"),
        ("intervention_rate", "干预率"),
        ("fallback_rate", "回退率"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    runs = [run for run in ("A", "B", "C", "D") if run in rows]
    for axis, (metric, label) in zip(axes.ravel(), metrics):
        values = [_num(rows[run][metric]) for run in runs]
        errors = [_num(rows[run].get(f"{metric}_std")) for run in runs]
        axis.bar(runs, values, yerr=errors, capsize=4, color=COLORS[: len(runs)])
        axis.set_title(label)
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle("主消融实验（测试集，3 种子）")
    fig.tight_layout()
    fig.savefig(OUT / "ablation_bars.png")
    plt.close(fig)


def threshold_bars() -> None:
    rows = _overall("threshold")
    if not rows:
        return
    runs = [run for run in ("TTC_FIXED", "MULTI_FIXED", "MULTI_DYNAMIC") if run in rows]
    metrics = [
        ("collision_rate", "碰撞率"),
        ("avg_speed", "平均速度 / (m/s)"),
        ("intervention_rate", "干预率"),
        ("fallback_rate", "回退率"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for axis, (metric, label) in zip(axes.ravel(), metrics):
        values = [_num(rows[run][metric]) for run in runs]
        errors = [_num(rows[run].get(f"{metric}_std")) for run in runs]
        axis.bar(runs, values, yerr=errors, capsize=4, color=COLORS[: len(runs)])
        axis.set_title(label)
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle("筛选方式对比（测试集，3 种子）")
    fig.tight_layout()
    fig.savefig(OUT / "threshold_bars.png")
    plt.close(fig)


def algorithm_bars() -> None:
    rows = _overall("algorithm")
    if not rows:
        return
    runs = [run for run in ("D_DQN", "D_DDQN") if run in rows]
    metrics = [
        ("collision_rate", "碰撞率"),
        ("avg_speed", "平均速度 / (m/s)"),
        ("avg_base_return", "基础回报"),
        ("dangerous_rate", "危险接近率"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    for axis, (metric, label) in zip(axes.ravel(), metrics):
        values = [_num(rows[run][metric]) for run in runs]
        errors = [_num(rows[run].get(f"{metric}_std")) for run in runs]
        axis.bar(runs, values, yerr=errors, capsize=5, color=COLORS[: len(runs)])
        axis.set_title(label)
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle("DQN 与 Double DQN（测试集，3 种子）")
    fig.tight_layout()
    fig.savefig(OUT / "algorithm_bars.png")
    plt.close(fig)


def noise_curves() -> None:
    rows = [
        row for row in _read(RESULTS / "noise" / "aggregate.csv")
        if row.get("scope") == "overall"
    ]
    if not rows:
        return
    fig, axis = plt.subplots(figsize=(6.4, 4.4))
    for run in ("A", "D"):
        subset = sorted(
            [row for row in rows if row["run"] == run],
            key=lambda row: _num(row.get("noise")),
        )
        if not subset:
            continue
        x = [_num(row.get("noise")) for row in subset]
        y = [_num(row.get("collision_rate")) for row in subset]
        yerr = [_num(row.get("collision_rate_std")) for row in subset]
        axis.errorbar(x, y, yerr=yerr, marker="o", capsize=4, label=run)
    axis.set_xlabel("观测噪声强度")
    axis.set_ylabel("碰撞率")
    axis.set_title("观测噪声下的性能退化")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(OUT / "noise_curves.png")
    plt.close(fig)


def prediction_curves() -> None:
    rows = [
        row for row in _read(RESULTS / "noise" / "aggregate.csv")
        if row.get("scope") == "overall"
    ]
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
    for run in ("A", "D"):
        subset = sorted(
            [row for row in rows if row["run"] == run],
            key=lambda row: _num(row.get("noise")),
        )
        if not subset:
            continue
        x = [_num(row.get("noise")) for row in subset]
        for axis, metric, label in (
            (axes[0], "prediction_precision", "精确率"),
            (axes[1], "prediction_recall", "召回率"),
        ):
            axis.plot(x, [_num(row.get(metric)) for row in subset], marker="o", label=run)
            axis.set_xlabel("观测噪声强度")
            axis.set_ylabel(label)
            axis.set_title(f"预测{label}（噪声实验）")
            axis.grid(alpha=0.25)
            axis.legend()
    fig.tight_layout()
    fig.savefig(OUT / "prediction_curves.png")
    plt.close(fig)


def generalization_bars() -> None:
    rows = [
        row for row in _read(RESULTS / "generalization" / "aggregate.csv")
        if row.get("scope") == "overall"
    ]
    if not rows:
        return
    behaviors = ["default", "aggressive", "conservative"]
    by_behavior = {row.get("behavior", "default"): row for row in rows}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for axis, metric, label in (
        (axes[0], "collision_rate", "碰撞率"),
        (axes[1], "avg_speed", "平均速度 / (m/s)"),
    ):
        values = [_num(by_behavior[name][metric]) if name in by_behavior else 0.0 for name in behaviors]
        errors = [_num(by_behavior[name].get(f"{metric}_std")) if name in by_behavior else 0.0 for name in behaviors]
        axis.bar(behaviors, values, yerr=errors, capsize=4, color=COLORS[:3])
        axis.set_title(label)
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle("交通行为分布偏移（D 组）")
    fig.tight_layout()
    fig.savefig(OUT / "generalization_bars.png")
    plt.close(fig)


def sensitivity_bars() -> None:
    rows = [
        row for row in _read(RESULTS / "sensitivity" / "aggregate.csv")
        if row.get("scope") == "overall"
    ]
    if not rows:
        return
    order = [
        "fixed_tau_0.30", "dynamic_tau_0.30", "alpha_0.30", "beta_0.30",
        "sensitivity_default", "weight_ttc_0.60", "beta_0.00", "alpha_0.00",
        "weight_ttc_0.20", "dynamic_tau_0.60", "fixed_tau_0.60",
    ]
    by_run = {row["run"]: row for row in rows}
    rows = [by_run[name] for name in order if name in by_run]
    labels = [
        "默认" if row["run"] == "sensitivity_default" else row["run"].replace("_", " ")
        for row in rows
    ]
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.4), sharex=True)
    for axis, metric, label in (
        (axes[0], "collision_rate", "碰撞率"),
        (axes[1], "intervention_rate", "干预率"),
    ):
        values = [_num(row[metric]) for row in rows]
        errors = [_num(row.get(f"{metric}_std")) for row in rows]
        bars = axis.bar(labels, values, yerr=errors, capsize=3, color="#4C72B0")
        if metric == "collision_rate":
            bars[labels.index("默认")].set_color("#C44E52")
        axis.set_ylabel(label)
        axis.grid(axis="y", alpha=0.25)
        axis.tick_params(axis="x", rotation=38)
        for tick in axis.get_xticklabels():
            tick.set_ha("right")
    fig.suptitle("筛选参数敏感性（固定 D 策略）")
    fig.tight_layout()
    fig.savefig(OUT / "sensitivity_bars.png")
    plt.close(fig)


def mechanism_bars() -> None:
    rows = _overall("mechanism")
    if not rows:
        return
    runs = [run for run in ("A_filter_off", "A_filter_on", "D_filter_off", "D_filter_on") if run in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for axis, metric, label in (
        (axes[0], "collision_rate", "碰撞率"),
        (axes[1], "avg_speed", "平均速度 / (m/s)"),
    ):
        values = [_num(rows[run][metric]) for run in runs]
        errors = [_num(rows[run].get(f"{metric}_std")) for run in runs]
        axis.bar(runs, values, yerr=errors, capsize=4, color=COLORS[: len(runs)])
        axis.set_title(label)
        axis.grid(axis="y", alpha=0.25)
        axis.tick_params(axis="x", rotation=20)
    fig.suptitle("同一策略开关筛选（机制实验）")
    fig.tight_layout()
    fig.savefig(OUT / "mechanism_bars.png")
    plt.close(fig)


def scenario_heatmap() -> None:
    rows = _read(RESULTS / "ablation" / "summary.csv")
    scenarios = ["normal", "brake", "cutin", "density"]
    runs = ["A", "B", "C", "D"]
    values = np.zeros((len(runs), len(scenarios)))
    for i, run in enumerate(runs):
        for j, scenario in enumerate(scenarios):
            subset = [
                row for row in rows
                if row.get("scope") == f"scenario:{scenario}" and row.get("run") == run
            ]
            values[i, j] = np.mean([_num(row.get("collision_rate")) for row in subset]) if subset else np.nan
    if np.all(np.isnan(values)):
        return
    fig, axis = plt.subplots(figsize=(6.4, 4.0))
    image = axis.imshow(values, cmap="YlOrRd", vmin=0.0, vmax=np.nanmax(values))
    axis.set_xticks(range(len(scenarios)), scenarios)
    axis.set_yticks(range(len(runs)), runs)
    for i in range(len(runs)):
        for j in range(len(scenarios)):
            axis.text(j, i, f"{values[i, j]:.3f}", ha="center", va="center", fontsize=9)
    fig.colorbar(image, ax=axis, label="碰撞率")
    axis.set_title("主消融分场景碰撞率")
    fig.tight_layout()
    fig.savefig(OUT / "scenario_heatmap.png")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    training_curves()
    ablation_pareto()
    ablation_bars()
    threshold_bars()
    algorithm_bars()
    noise_curves()
    prediction_curves()
    generalization_bars()
    sensitivity_bars()
    mechanism_bars()
    scenario_heatmap()
    print(f"wrote figures to {OUT}")


if __name__ == "__main__":
    main()

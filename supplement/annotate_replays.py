"""Regenerate report replay plots from the two audit decision logs."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager



def plot(source, output, failed):
    with source.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    steps = [int(row["decision"]) for row in rows]
    scores = [json.loads(row["q_values"]) for row in rows]
    risks = [float(row["risk"]) for row in rows]
    allowed = [len(json.loads(row["allowed"])) for row in rows]
    blocked = [len(json.loads(row["blocked"])) for row in rows]
    labels = ["左换道", "保持", "右换道", "加速", "减速"]
    fig, axes = plt.subplots(3, 1, figsize=(10.8, 6.4), sharex=True,
                             gridspec_kw={"height_ratios": [2, 2, 1.3]})
    colors = ["#5064a1", "#63755f", "#a75e20", "#bc4f74", "#545454"]
    for i, (label, color) in enumerate(zip(labels, colors)):
        axes[0].plot(steps, [row[i] for row in scores], label=label, color=color, lw=1)
    axes[0].set_ylabel("Q 值")
    axes[0].legend(ncols=5, loc="upper left", fontsize=9)
    axes[1].plot(steps, risks, color="#315985", label="所选动作风险", lw=1.4)
    axes[1].plot(steps, [float(row["threshold"]) for row in rows],
                 ls="--", color="#75608a", label="筛选阈值")
    axes[1].set_ylim(-0.02, 0.95)
    axes[1].set_ylabel("风险分数")
    axes[1].legend(loc="upper left", ncols=2, fontsize=9)
    axes[2].bar(steps, allowed, color="#96b4a2", label="允许")
    axes[2].bar(steps, blocked, bottom=allowed, color="#e1a188", label="屏蔽")
    for step, row in zip(steps, rows):
        action = int(row["action"])
        axes[2].scatter(step, 0.25 + action * 0.10, s=6, color=colors[action], zorder=4)
    axes[2].set_ylim(0, 7.3)
    axes[2].legend(loc="upper left", ncols=2, fontsize=9)
    axes[2].set(xlabel="决策步", ylabel="候选数")

    final = steps[-1]
    fallback = [i for i, row in enumerate(rows) if row["fallback"].lower() == "true"]
    assert [steps[i] for i in fallback] == ([41] if failed else [])
    assert final == (90 if failed else 200)
    events = [(i, f"第{steps[i]}步  回退", "#996318") for i in fallback]
    events.append((len(rows) - 1, f"第{final}步  {'碰撞' if failed else '无碰撞到时'}",
                   "#a53638" if failed else "#2b6f52"))
    for i, label, color in events:
        for axis in axes:
            axis.axvline(steps[i], color=color, lw=1, alpha=0.85, ls=":")
        axes[1].scatter(steps[i], risks[i], color=color, s=23, zorder=5)
        offset = -8 if steps[i] == final else 8
        axes[1].annotate(label, (steps[i], risks[i]), xytext=(offset, 19),
                         textcoords="offset points", ha="right" if offset < 0 else "left",
                         fontsize=10, color=color, arrowprops={"arrowstyle": "-", "color": color})
    for axis in axes:
        axis.grid(axis="y", alpha=0.2)
    axes[2].set_xlim(0, final + 3)
    fig.tight_layout()
    fig.savefig(output, dpi=185, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video_folder", type=Path)
    parser.add_argument("figures_folder", type=Path)
    args = parser.parse_args()
    preferred = ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei"]
    installed = set(font_manager.get_font_names())
    plt.rcParams["font.sans-serif"] = [name for name in preferred if name in installed] + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    for name, output, failed in [
        ("D_FIXED_cutin_seed3102", "replay_timeline.png", False),
        ("D_FIXED_density_seed3181", "replay_failure_timeline.png", True),
    ]:
        plot(args.video_folder / name / "decisions.csv", args.figures_folder / output, failed)

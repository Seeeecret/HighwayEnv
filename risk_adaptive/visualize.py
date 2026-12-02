"""Render annotated policy replays (GIF) and decision timelines."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from .config import ACTION_LABELS, method_config
from .env import RiskAdaptiveEnv
from .evaluate import load_agent
from .utils import action_label, write_json
from .wrapper import RiskAdaptiveWrapper


COLORS = {
    0: (66, 135, 245),
    1: (120, 120, 120),
    2: (240, 160, 40),
    3: (60, 180, 90),
    4: (200, 70, 70),
}


def _font(size: int, bold: bool = False):
    candidates = [
        "C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _world_to_pixel(env, position) -> tuple[int, int] | None:
    viewer = getattr(env.unwrapped, "viewer", None)
    if viewer is None:
        return None
    surface = viewer.sim_surface
    x, y = surface.pos2pix(float(position[0]), float(position[1]))
    if 0 <= x < surface.get_width() and 0 <= y < surface.get_height():
        return int(x), int(y)
    return None


def annotate_frame(
    frame: np.ndarray,
    env,
    info: dict[str, Any],
    q_values: np.ndarray,
    action: int,
    trail: list[list[float]],
    reward: float | None = None,
) -> Image.Image:
    image = Image.fromarray(frame).convert("RGBA")
    draw = ImageDraw.Draw(image, "RGBA")
    risk = info.get("risk", {})
    trajectory = risk.get("trajectory")
    if trajectory is not None:
        points = [point for point in (_world_to_pixel(env, item) for item in trajectory) if point]
        if len(points) >= 2:
            draw.line(points, fill=(0, 220, 255, 230), width=3)
        for point in points:
            draw.ellipse((point[0] - 3, point[1] - 3, point[0] + 3, point[1] + 3), fill=(0, 220, 255, 255))
    if len(trail) >= 2:
        points = [point for point in (_world_to_pixel(env, item) for item in trail) if point]
        if len(points) >= 2:
            draw.line(points, fill=(255, 140, 0, 200), width=3)
    ego = env.unwrapped.vehicle
    ego_pixel = _world_to_pixel(env, ego.position)
    if ego_pixel:
        draw.ellipse(
            (ego_pixel[0] - 6, ego_pixel[1] - 6, ego_pixel[0] + 6, ego_pixel[1] + 6),
            outline=(255, 255, 255, 255),
            width=2,
        )

    font = _font(14)
    small = _font(12)
    panel = Image.new("RGBA", (370, 188), (10, 14, 22, 190))
    image.alpha_composite(panel, (8, 6))
    x0, y0 = 18, 12
    draw.text((x0, y0), f"Step {risk.get('executed', -1)}  t={env.unwrapped.time:.1f}s", font=_font(14, True), fill=(255, 255, 255, 255))
    y = y0 + 22
    draw.text((x0, y), f"Action: {action_label(action)}    reward={reward if reward is not None else 0.0:.2f}", font=font, fill=(230, 230, 230, 255))
    y += 20
    q_text = "  ".join(f"{ACTION_LABELS[index][:2]}={q_values[index]:+.2f}" for index in range(len(q_values)))
    draw.text((x0, y), f"Q: {q_text}", font=small, fill=(200, 220, 255, 255))
    y += 18
    components = risk.get("chosen_components", [0, 0, 0, 0])
    threshold = risk.get("threshold")
    threshold_text = "off" if threshold is None else f"{threshold:.2f}"
    draw.text(
        (x0, y),
        f"Risk {risk.get('chosen_risk', 0.0):.2f} [TTC {components[0]:.2f} gap {components[1]:.2f} "
        f"rear {components[2]:.2f} conflict {components[3]:.2f}]",
        font=small,
        fill=(255, 210, 180, 255),
    )
    y += 18
    draw.text(
        (x0, y),
        f"tau={threshold_text}  D={risk.get('density', 0.0):.2f}  U={risk.get('uncertainty', 0.0):.2f}  "
        f"TTC={risk.get('actual_ttc', math.inf):.1f}s",
        font=small,
        fill=(210, 255, 210, 255),
    )
    y += 18
    allowed = risk.get("allowed", [])
    blocked = risk.get("blocked", [])
    draw.text((x0, y), f"Allowed: {[action_label(item) for item in allowed]}", font=small, fill=(150, 240, 150, 255))
    y += 17
    draw.text((x0, y), f"Blocked: {[action_label(item) for item in blocked]}", font=small, fill=(255, 150, 150, 255))
    y += 17
    fallback = "  FALLBACK" if risk.get("fallback") else ""
    draw.text((x0, y), f"Speed {env.unwrapped.vehicle.speed:.1f} m/s{fallback}", font=small, fill=(230, 230, 230, 255))
    return image.convert("RGB")


def visualize_episode(
    model_path: str | Path,
    method: str,
    scenario: str,
    seed: int,
    output_dir: str | Path,
    split: str = "test",
    density: str = "mid",
    noise: float = 0.0,
    behavior: str = "default",
    max_steps: int | None = None,
) -> dict[str, Any]:
    config = method_config(method)
    config.observation.noise = noise
    agent = load_agent(model_path, config)
    env = RiskAdaptiveEnv(
        project_config=config,
        render_mode="rgb_array",
        scenario=scenario,
        split=split,
        density=density,
        traffic_behavior=behavior,
        noise=noise,
    )
    env = RiskAdaptiveWrapper(env, config)
    env.unwrapped.set_scenario(scenario, split=split, density=density, traffic_behavior=behavior)
    obs, info = env.reset(seed=seed)
    n_actions = int(env.action_space.n)
    frames: list[Image.Image] = []
    records: list[dict[str, Any]] = []
    trail: list[list[float]] = [np.asarray(env.unwrapped.vehicle.position).tolist()]
    episode_return = 0.0
    decision = 0

    while True:
        prompt_frame = env.render()
        mask = obs[-n_actions:]
        q_values = agent.q_values(obs)
        action = agent.act(obs, mask, epsilon=0.0)
        next_obs, reward, terminated, truncated, next_info = env.step(action)
        episode_return += float(reward)
        decision += 1
        risk = next_info["risk"]
        frames.append(
            annotate_frame(
                prompt_frame,
                env,
                {**next_info, "risk": {**risk, "executed": action}},
                q_values,
                action,
                trail,
                reward=float(reward),
            )
        )
        current_position = np.asarray(env.unwrapped.vehicle.position).tolist()
        trail.append(current_position)
        records.append(
            {
                "decision": decision,
                "time": float(env.unwrapped.time),
                "action": int(action),
                "label": action_label(action),
                "q_values": [float(value) for value in q_values],
                "reward": float(reward),
                "risk": float(risk["chosen_risk"]),
                "components": [float(value) for value in risk["chosen_components"]],
                "threshold": risk["threshold"],
                "density": float(risk["density"]),
                "uncertainty": float(risk["uncertainty"]),
                "allowed": [int(item) for item in risk["allowed"]],
                "blocked": [int(item) for item in risk["blocked"]],
                "fallback": bool(risk["fallback"]),
                "actual_ttc": float(risk["actual_ttc"]),
                "speed": float(env.unwrapped.vehicle.speed),
            }
        )
        obs = next_obs
        info = next_info
        if terminated or truncated:
            break
        if max_steps is not None and decision >= max_steps:
            break

    final_frame = env.render()
    frames.append(annotate_frame(final_frame, env, info, agent.q_values(obs), 1, trail))
    env.close()

    output = Path(output_dir) / f"{method}_{scenario}_seed{seed}"
    output.mkdir(parents=True, exist_ok=True)
    gif_path = output / "policy.gif"
    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=200,
        loop=0,
        optimize=True,
    )
    video_path = output / "policy.mp4"
    try:
        import imageio.v2 as imageio

        with imageio.get_writer(
            video_path, fps=5, codec="libx264", quality=7, macro_block_size=8
        ) as writer:
            for frame in frames:
                writer.append_data(np.asarray(frame))
    except Exception as exc:  # noqa: BLE001
        print(f"mp4 encoding skipped: {exc!r}")
        video_path = None
    timeline_path = output / "timeline.png"
    density_cn = {"low": "低", "mid": "中", "high": "高"}
    plot_timeline(
        records,
        timeline_path,
        title=f"{method} / {scenario} / seed {seed} / {density_cn.get(density, density)}密度",
    )
    with (output / "decisions.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = list(records[0].keys()) if records else ["decision"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    summary = {
        "method": method,
        "scenario": scenario,
        "seed": seed,
        "density": density,
        "noise": noise,
        "behavior": behavior,
        "decisions": len(records),
        "return": episode_return,
        "collision": int(env.unwrapped.vehicle.crashed) if env.unwrapped.vehicle is not None else 0,
        "frames": len(frames),
        "gif": str(gif_path),
        "video": str(video_path) if video_path else "",
        "timeline": str(timeline_path),
    }
    write_json(output / "summary.json", summary)
    return summary


def plot_timeline(records: list[dict[str, Any]], path: str | Path, title: str = "") -> None:
    if not records:
        return
    action_cn = {
        0: "左换道",
        1: "保持",
        2: "右换道",
        3: "加速",
        4: "减速",
    }
    steps = np.arange(1, len(records) + 1)
    q_values = np.array([record["q_values"] for record in records])
    risks = np.array([record["risk"] for record in records])
    thresholds = np.array(
        [record["threshold"] if record["threshold"] is not None else np.nan for record in records]
    )
    allowed_counts = np.array([len(record["allowed"]) for record in records])
    blocked_counts = np.array([len(record["blocked"]) for record in records])
    actions = np.array([record["action"] for record in records])

    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, gridspec_kw={"height_ratios": [2, 2, 1]})
    for action in range(q_values.shape[1]):
        axes[0].plot(
            steps,
            q_values[:, action],
            label=action_cn.get(action, action_label(action)),
            color=np.array(COLORS[action]) / 255.0,
        )
    axes[0].set_ylabel("Q 值")
    axes[0].legend(ncol=5, fontsize=8, loc="upper right")
    axes[0].grid(alpha=0.25)

    axes[1].plot(steps, risks, color="tab:red", label="所选动作风险")
    axes[1].plot(steps, thresholds, color="tab:purple", linestyle="--", label="阈值 τ")
    axes[1].fill_between(steps, 0, 1, color="tab:red", alpha=0.05)
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("风险")
    axes[1].legend(fontsize=8, loc="upper right")
    axes[1].grid(alpha=0.25)

    axes[2].bar(steps, allowed_counts, color="tab:green", alpha=0.5, label="允许")
    axes[2].bar(steps, blocked_counts, bottom=allowed_counts, color="tab:red", alpha=0.5, label="被屏蔽")
    for index, action in enumerate(actions):
        axes[2].scatter(steps[index], 0.05 + 0.15 * (action / max(1, q_values.shape[1] - 1)),
                        color=np.array(COLORS[action]) / 255.0, s=12)
    axes[2].set_ylabel("动作数")
    axes[2].set_xlabel("决策步")
    axes[2].set_ylim(0, 6.2)
    axes[2].legend(fontsize=8, ncol=2, loc="upper right")
    axes[2].grid(alpha=0.2)
    fig.suptitle(title)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a policy replay GIF and timeline.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--method", default="D")
    parser.add_argument("--scenario", default="cutin", choices=["normal", "brake", "cutin", "density"])
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--split", default="test", choices=["train", "val", "test", "final", "prediction"])
    parser.add_argument("--density", default="mid", choices=["low", "mid", "high"])
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--behavior", default="default", choices=["default", "aggressive", "conservative"])
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--out", default="visualizations")
    args = parser.parse_args()
    summary = visualize_episode(
        args.model,
        args.method,
        args.scenario,
        args.seed,
        args.out,
        split=args.split,
        density=args.density,
        noise=args.noise,
        behavior=args.behavior,
        max_steps=args.max_steps,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

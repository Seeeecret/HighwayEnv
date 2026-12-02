"""Reproduce the ablation, threshold, algorithm, generalization and noise experiments."""

from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import N_ACTIONS, method_config
from .evaluate import evaluate_agent, load_agent
from .metrics import relative_change, save_episodes_csv, save_summary_rows
from .train import train
from .utils import wilson_interval, write_json


def _model_path(runs_dir: Path, run: str, seed: int) -> Path:
    """Fixed-budget evaluation uses the final checkpoint, not a noisy best-of-40."""
    return runs_dir / run / f"seed_{seed}" / "last.pt"


def _ensure_model(
    run: str,
    config,
    seed: int,
    runs_dir: Path,
    steps: int | None,
    skip_train: bool,
) -> Path:
    path = _model_path(runs_dir, run, seed)
    if path.exists() or skip_train:
        return path
    train(
        run,
        seed,
        config=config,
        output_dir=runs_dir,
        total_steps=steps,
        validate=steps is None,
        verbose=True,
    )
    return path


def _rows_from_result(
    stage: str,
    run: str,
    seed: int,
    result: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    extra = extra or {}
    rows = []
    scopes = [("overall", result["summary"])]
    scopes += [(f"scenario:{name}", summary) for name, summary in result["by_scenario"].items()]
    for scope, summary in scopes:
        row = {
            "stage": stage,
            "run": run,
            "seed": seed,
            "scope": scope,
            **extra,
        }
        for key, value in summary.items():
            if key in {"label"}:
                continue
            row[key] = value
        rows.append(row)
    return rows


def _aggregate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for row in rows:
        key = (
            row["stage"],
            row["run"],
            row["scope"],
            row.get("noise", 0.0),
            row.get("behavior", "default"),
        )
        groups.setdefault(key, []).append(row)
    aggregated = []
    for key, group in sorted(groups.items()):
        stage, run, scope, noise, behavior = key
        entry = {
            "stage": stage,
            "run": run,
            "scope": scope,
            "noise": noise,
            "behavior": behavior,
            "seeds": len(group),
        }
        for metric in [
            "collision_rate",
            "dangerous_rate",
            "avg_speed",
            "avg_distance",
            "avg_return",
            "avg_base_return",
            "lane_changes_per_episode",
            "screening_rate",
            "intervention_rate",
            "fallback_rate",
            "replacement_rate",
            "decision_latency_ms",
            "policy_forward_ms",
            "risk_compute_ms",
            "prediction_precision",
            "prediction_recall",
            "prediction_false_positive_rate",
            "prediction_false_negative_rate",
            *[f"blocked_action_{action}_rate" for action in range(N_ACTIONS)],
        ]:
            values = [float(row.get(metric, 0.0)) for row in group]
            entry[metric] = float(np.mean(values))
            entry[f"{metric}_std"] = float(np.std(values, ddof=0))
        collisions = int(sum(int(row.get("collision_count", 0)) for row in group))
        episodes = int(sum(int(row.get("episodes", 0)) for row in group))
        low, high = wilson_interval(collisions, episodes)
        entry["collision_wilson_low"] = low
        entry["collision_wilson_high"] = high
        entry["episodes"] = episodes
        aggregated.append(entry)
    return aggregated


def _comparison_row(stage: str, baseline: dict[str, Any], candidate: dict[str, Any], label: str) -> dict[str, Any]:
    row: dict[str, Any] = {
        "stage": stage,
        "comparison": label,
        "baseline": baseline["run"],
        "candidate": candidate["run"],
        "scope": baseline["scope"],
        "episodes": candidate.get("episodes", 0),
    }
    for metric in ("collision_rate", "avg_speed", "intervention_rate", "screening_rate"):
        base_value = float(baseline.get(metric, 0.0))
        candidate_value = float(candidate.get(metric, 0.0))
        row[f"{metric}_baseline"] = base_value
        row[f"{metric}_candidate"] = candidate_value
        row[f"{metric}_delta"] = candidate_value - base_value
        row[f"{metric}_relative"] = relative_change(base_value, candidate_value)
    row["collision_wilson_low"] = candidate.get("collision_wilson_low", 0.0)
    row["collision_wilson_high"] = candidate.get("collision_wilson_high", 0.0)
    return row


def _stage_comparisons(stage: str, aggregate: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = [row for row in aggregate if row.get("scope") == "overall"]
    comparisons: list[dict[str, Any]] = []
    if stage in {"ablation", "threshold", "algorithm"}:
        baseline_name = {
            "ablation": "A",
            "threshold": "TTC_FIXED",
            "algorithm": "D_DQN",
        }[stage]
        baseline = next((row for row in rows if row["run"] == baseline_name), None)
        if baseline is None:
            return comparisons
        for row in rows:
            if row["run"] != baseline_name:
                comparisons.append(_comparison_row(stage, baseline, row, row["run"]))
    elif stage == "generalization":
        baseline = next((row for row in rows if row.get("behavior") == "default"), None)
        if baseline is None:
            return comparisons
        for row in rows:
            if row.get("behavior") != "default":
                comparisons.append(
                    _comparison_row(stage, baseline, row, str(row.get("behavior")))
                )
    elif stage == "noise":
        for run in sorted({row["run"] for row in rows}):
            run_rows = [row for row in rows if row["run"] == run]
            baseline = next((row for row in run_rows if float(row.get("noise", 0.0)) == 0.0), None)
            if baseline is None:
                continue
            for row in run_rows:
                noise = float(row.get("noise", 0.0))
                if noise > 0:
                    comparisons.append(
                        _comparison_row(stage, baseline, row, f"{run} noise={noise}")
                    )
    elif stage == "sensitivity":
        baseline = next((row for row in rows if row["run"] == "sensitivity_default"), None)
        if baseline is not None:
            for row in rows:
                if row["run"] != "sensitivity_default":
                    comparisons.append(_comparison_row(stage, baseline, row, row["run"]))
    return comparisons


def _save_stage_comparisons(
    stage: str, aggregate: list[dict[str, Any]], results_dir: Path
) -> list[dict[str, Any]]:
    comparisons = _stage_comparisons(stage, aggregate)
    save_summary_rows(results_dir / stage / "comparisons.csv", comparisons)
    write_json(
        results_dir / stage / "aggregate.json",
        {"rows": aggregate, "comparisons": comparisons},
    )
    return comparisons


def _write_training_outputs(runs_dir: Path, results_dir: Path) -> None:
    if not runs_dir.exists():
        return
    summary_rows: list[dict[str, Any]] = []
    run_dirs = sorted(path for path in runs_dir.iterdir() if path.is_dir())
    for run_dir in run_dirs:
        seed_dirs = sorted(run_dir.glob("seed_*"))
        log_series: list[dict[str, np.ndarray]] = []
        for seed_dir in seed_dirs:
            summary_path = seed_dir / "training_summary.json"
            if summary_path.exists():
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                validation = summary.get("best_validation") or {}
                summary_rows.append(
                    {
                        "run": run_dir.name,
                        "seed": summary.get("seed"),
                        "steps": summary.get("steps"),
                        "training_time_s": summary.get("training_time_s"),
                        "episodes": summary.get("episodes"),
                        "final_loss": summary.get("final_loss"),
                        "updates": summary.get("updates"),
                        "final_validation_collision": validation.get("collision_rate"),
                        "final_validation_speed": validation.get("avg_speed"),
                    }
                )
            log_path = seed_dir / "train_log.csv"
            if not log_path.exists():
                continue
            with log_path.open(newline="", encoding="utf-8") as handle:
                log_rows = list(csv.DictReader(handle))
            if not log_rows:
                continue
            log_series.append(
                {
                    "step": np.array([int(row["step"]) for row in log_rows], dtype=float),
                    "loss": np.array([float(row["loss"]) for row in log_rows], dtype=float),
                    "return": np.array([float(row["return"]) for row in log_rows], dtype=float),
                }
            )
        if not log_series:
            continue
        common_steps = sorted(
            set.intersection(*[set(int(step) for step in series["step"]) for series in log_series])
        )
        if not common_steps:
            continue
        step_array = np.array(common_steps, dtype=float)
        losses = np.stack(
            [
                np.array(
                    [
                        series["loss"][int(np.where(series["step"] == step)[0][0])]
                        for step in common_steps
                    ]
                )
                for series in log_series
            ]
        )
        returns = np.stack(
            [
                np.array(
                    [
                        series["return"][int(np.where(series["step"] == step)[0][0])]
                        for step in common_steps
                    ]
                )
                for series in log_series
            ]
        )
        window = min(9, max(1, len(step_array) // 10))
        smoothed_steps = step_array[window - 1 :]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        for values, axis, label in (
            (losses, axes[0], "TD loss"),
            (returns, axes[1], "Episode return"),
        ):
            mean = values.mean(axis=0)
            std = values.std(axis=0)
            kernel = np.ones(window) / window
            mean = np.convolve(mean, kernel, mode="valid")
            std = np.sqrt(np.convolve(std ** 2, kernel, mode="valid"))
            axis.plot(smoothed_steps, mean, color="#4C72B0", label=f"{len(log_series)} seed(s)")
            if len(log_series) > 1:
                axis.fill_between(smoothed_steps, mean - std, mean + std, color="#4C72B0", alpha=0.18)
            axis.set_title(label)
            axis.set_xlabel("Training step")
            axis.grid(alpha=0.25)
        if np.all(losses > 0):
            axes[0].set_yscale("log")
        axes[0].set_ylabel("Loss (moving average)")
        axes[1].set_ylabel("Return (moving average)")
        fig.suptitle(run_dir.name)
        fig.tight_layout()
        destination = results_dir / "training_curves" / f"{run_dir.name}.png"
        destination.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destination, dpi=140)
        plt.close(fig)
    save_summary_rows(results_dir / "training_summary.csv", summary_rows)


def _evaluate_run(
    stage: str,
    run: str,
    config,
    seed: int,
    model_path: Path,
    episodes: int,
    scenarios: tuple[str, ...],
    noise: float = 0.0,
    behavior: str = "default",
    extra: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    agent = load_agent(model_path, config, seed=seed)
    result = evaluate_agent(
        agent,
        config,
        split="test",
        episodes=episodes,
        scenarios=scenarios,
        noise=noise,
        behavior=behavior,
    )
    rows = _rows_from_result(stage, run, seed, result, {"noise": noise, "behavior": behavior, **(extra or {})})
    return rows, result["episodes"]


def _run_train_eval_stage(
    stage: str,
    runs: dict[str, Any],
    seeds: tuple[int, ...],
    config,
    runs_dir: Path,
    results_dir: Path,
    episodes: int,
    scenarios: tuple[str, ...],
    steps: int | None,
    skip_train: bool,
    extra: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    episodes_all: list[dict[str, Any]] = []
    for run, run_config in runs.items():
        for seed in seeds:
            model_path = _ensure_model(run, run_config, seed, runs_dir, steps, skip_train)
            if not model_path.exists():
                print(f"[skip] missing model {model_path}")
                continue
            run_rows, run_episodes = _evaluate_run(
                stage,
                run,
                run_config,
                seed,
                model_path,
                episodes,
                scenarios,
                extra=extra,
            )
            rows.extend(run_rows)
            episodes_all.extend(run_episodes)
    save_episodes_csv(results_dir / stage / "episodes.csv", episodes_all)
    save_summary_rows(results_dir / stage / "summary.csv", rows)
    aggregated = _aggregate_rows(rows)
    save_summary_rows(results_dir / stage / "aggregate.csv", aggregated)
    write_json(results_dir / stage / "aggregate.json", {"rows": aggregated})
    return aggregated


def _plot_bars(aggregate: list[dict[str, Any]], stage: str, path: Path) -> None:
    rows = [row for row in aggregate if row["stage"] == stage and row["scope"] == "overall"]
    if not rows:
        return
    runs = [row["run"] for row in rows]
    metrics = [
        ("collision_rate", "Collision rate"),
        ("dangerous_rate", "Dangerous approach rate"),
        ("avg_speed", "Average speed [m/s]"),
        ("intervention_rate", "Intervention rate"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for axis, (metric, label) in zip(axes.ravel(), metrics):
        values = [row[metric] for row in rows]
        errors = [row.get(f"{metric}_std", 0.0) for row in rows]
        axis.bar(runs, values, yerr=errors, capsize=4, color=["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"][: len(runs)])
        axis.set_title(label)
        axis.grid(axis="y", alpha=0.25)
        axis.tick_params(axis="x", rotation=20)
    fig.suptitle(stage)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _plot_noise(aggregate: list[dict[str, Any]], path: Path) -> None:
    rows = [row for row in aggregate if row["stage"] == "noise" and row["scope"] == "overall"]
    if not rows:
        return
    fig, axis = plt.subplots(figsize=(7, 4.5))
    for run in sorted({row["run"] for row in rows}):
        subset = sorted([row for row in rows if row["run"] == run], key=lambda row: row["noise"])
        x = [row["noise"] for row in subset]
        y = [row["collision_rate"] for row in subset]
        yerr = [row.get("collision_rate_std", 0.0) for row in subset]
        axis.errorbar(x, y, yerr=yerr, marker="o", capsize=4, label=run)
    axis.set_xlabel("Observation noise level")
    axis.set_ylabel("Collision rate")
    axis.set_title("Robustness to observation noise")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _plot_generalization(aggregate: list[dict[str, Any]], path: Path) -> None:
    rows = [row for row in aggregate if row["stage"] == "generalization"]
    if not rows:
        return
    scopes = sorted({row["scope"] for row in rows})
    behaviors = sorted({row["behavior"] for row in rows})
    fig, axis = plt.subplots(figsize=(10, 4.5))
    width = 0.8 / max(1, len(behaviors))
    for index, behavior in enumerate(behaviors):
        values = []
        for scope in scopes:
            matches = [row for row in rows if row["scope"] == scope and row["behavior"] == behavior]
            values.append(float(np.mean([row["collision_rate"] for row in matches])) if matches else 0.0)
        axis.bar(np.arange(len(scopes)) + index * width, values, width=width, label=behavior)
    axis.set_xticks(np.arange(len(scopes)) + width * (len(behaviors) - 1) / 2)
    axis.set_xticklabels(scopes, rotation=25, ha="right")
    axis.set_ylabel("Collision rate")
    axis.set_title("Generalization across scenarios and traffic behaviors")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _sensitivity_variants(base) -> list[tuple[str, Any]]:
    """One-factor-at-a-time screening sensitivity around the default D configuration."""
    variants: list[tuple[str, Any]] = []
    default = copy.deepcopy(base)
    default.method = "sensitivity_default"
    variants.append((default.method, default))
    for weight in (0.2, 0.6):
        config = copy.deepcopy(base)
        config.method = f"weight_ttc_{weight:.2f}"
        remainder = (1.0 - weight) / 3.0
        config.risk.weights = (weight, remainder, remainder, remainder)
        config.filter.mode = "dynamic_multi"
        variants.append((config.method, config))
    for threshold in (0.30, 0.60):
        config = copy.deepcopy(base)
        config.method = f"dynamic_tau_{threshold:.2f}"
        config.risk.tau0 = threshold
        config.filter.mode = "dynamic_multi"
        variants.append((config.method, config))
        fixed = copy.deepcopy(base)
        fixed.method = f"fixed_tau_{threshold:.2f}"
        fixed.risk.tau0 = threshold
        fixed.filter.mode = "fixed_multi"
        variants.append((fixed.method, fixed))
    for alpha in (0.0, 0.30):
        config = copy.deepcopy(base)
        config.method = f"alpha_{alpha:.2f}"
        config.risk.alpha = alpha
        config.filter.mode = "dynamic_multi"
        variants.append((config.method, config))
    for beta in (0.0, 0.30):
        config = copy.deepcopy(base)
        config.method = f"beta_{beta:.2f}"
        config.risk.beta = beta
        config.filter.mode = "dynamic_multi"
        variants.append((config.method, config))
    return variants


def _run_sensitivity_stage(
    seeds: tuple[int, ...],
    base,
    runs_dir: Path,
    results_dir: Path,
    episodes: int,
    steps: int | None,
    skip_train: bool,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    episodes_all: list[dict[str, Any]] = []
    variants = _sensitivity_variants(base)
    for seed in seeds:
        model_path = _ensure_model("D", base, seed, runs_dir, steps, skip_train)
        if not model_path.exists():
            continue
        for label, config in variants:
            run_rows, run_episodes = _evaluate_run(
                "sensitivity",
                label,
                config,
                seed,
                model_path,
                episodes,
                base.scenario.test_scenarios,
            )
            rows.extend(run_rows)
            episodes_all.extend(run_episodes)
    save_episodes_csv(results_dir / "sensitivity" / "episodes.csv", episodes_all)
    save_summary_rows(results_dir / "sensitivity" / "summary.csv", rows)
    aggregated = _aggregate_rows(rows)
    save_summary_rows(results_dir / "sensitivity" / "aggregate.csv", aggregated)
    _plot_sensitivity(aggregated, results_dir / "sensitivity" / "sensitivity.png")
    return aggregated


def _plot_sensitivity(aggregate: list[dict[str, Any]], path: Path) -> None:
    rows = [row for row in aggregate if row["scope"] == "overall"]
    if not rows:
        return
    labels = [row["run"] for row in rows]
    metrics = [
        ("collision_rate", "Collision rate"),
        ("avg_speed", "Average speed [m/s]"),
        ("intervention_rate", "Intervention rate"),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(11, 9))
    for axis, (metric, title) in zip(axes, metrics):
        values = [float(row[metric]) for row in rows]
        errors = [float(row.get(f"{metric}_std", 0.0)) for row in rows]
        axis.bar(labels, values, yerr=errors, capsize=3, color="#4C72B0")
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
        axis.tick_params(axis="x", rotation=35)
    fig.suptitle("Screening parameter sensitivity (fixed D policy)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def run_experiments(
    stages: tuple[str, ...],
    seeds: tuple[int, ...],
    runs_dir: str | Path,
    results_dir: str | Path,
    episodes: int | None = None,
    steps: int | None = None,
    smoke: bool = False,
    skip_train: bool = False,
) -> dict[str, Any]:
    runs_dir = Path(runs_dir)
    results_dir = Path(results_dir)
    base = method_config("D")
    episodes = int(episodes or base.evaluation.episodes_per_scenario)
    if smoke:
        seeds = seeds[:1]
        episodes = min(episodes, 3)
        steps = steps or 2000
        base.train.validation_episodes = 2
        base.train.eval_every = 1000
    summary: dict[str, Any] = {"stages": {}, "seeds": list(seeds), "episodes": episodes}
    stage_names: list[str] = []
    if "all" in stages:
        stage_names.extend(("ablation", "threshold", "algorithm", "generalization", "noise"))
    for stage_name in stages:
        if stage_name != "all" and stage_name not in stage_names:
            stage_names.append(stage_name)

    if "ablation" in stage_names:
        runs = {
            "A": method_config("A"),
            "B": method_config("B"),
            "C": method_config("C"),
            "D": method_config("D"),
        }
        aggregate = _run_train_eval_stage(
            "ablation", runs, seeds, base, runs_dir, results_dir, episodes,
            base.scenario.test_scenarios, steps, skip_train,
        )
        _plot_bars(aggregate, "ablation", results_dir / "ablation" / "bars.png")
        summary["stages"]["ablation"] = aggregate
        summary.setdefault("comparisons", {})["ablation"] = _save_stage_comparisons(
            "ablation", aggregate, results_dir
        )

    if "threshold" in stage_names:
        runs = {
            "TTC_FIXED": method_config("TTC_FIXED"),
            "MULTI_FIXED": method_config("MULTI_FIXED"),
            "MULTI_DYNAMIC": method_config("MULTI_DYNAMIC"),
        }
        aggregate = _run_train_eval_stage(
            "threshold", runs, seeds, base, runs_dir, results_dir, episodes,
            base.scenario.test_scenarios, steps, skip_train,
        )
        _plot_bars(aggregate, "threshold", results_dir / "threshold" / "bars.png")
        summary["stages"]["threshold"] = aggregate
        summary.setdefault("comparisons", {})["threshold"] = _save_stage_comparisons(
            "threshold", aggregate, results_dir
        )

    if "algorithm" in stage_names:
        dqn_config = method_config("D")
        dqn_config.method = "D_DQN"
        dqn_config.agent.double_dqn = False
        ddqn_config = method_config("D")
        ddqn_config.method = "D_DDQN"
        ddqn_config.agent.double_dqn = True
        runs = {"D_DQN": dqn_config, "D_DDQN": ddqn_config}
        aggregate = _run_train_eval_stage(
            "algorithm", runs, seeds, base, runs_dir, results_dir, episodes,
            base.scenario.test_scenarios, steps, skip_train,
        )
        _plot_bars(aggregate, "algorithm", results_dir / "algorithm" / "bars.png")
        summary["stages"]["algorithm"] = aggregate
        summary.setdefault("comparisons", {})["algorithm"] = _save_stage_comparisons(
            "algorithm", aggregate, results_dir
        )

    if "generalization" in stage_names:
        rows: list[dict[str, Any]] = []
        episodes_all: list[dict[str, Any]] = []
        for seed in seeds:
            model_path = _ensure_model("D", base, seed, runs_dir, steps, skip_train)
            if not model_path.exists():
                continue
            for behavior in ("default", "aggressive", "conservative"):
                run_rows, run_episodes = _evaluate_run(
                    "generalization", "D", base, seed, model_path, episodes,
                    base.scenario.test_scenarios, behavior=behavior,
                )
                rows.extend(run_rows)
                episodes_all.extend(run_episodes)
        save_episodes_csv(results_dir / "generalization" / "episodes.csv", episodes_all)
        save_summary_rows(results_dir / "generalization" / "summary.csv", rows)
        aggregated = _aggregate_rows(rows)
        save_summary_rows(results_dir / "generalization" / "aggregate.csv", aggregated)
        write_json(results_dir / "generalization" / "aggregate.json", {"rows": aggregated})
        _plot_generalization(aggregated, results_dir / "generalization" / "bars.png")
        summary["stages"]["generalization"] = aggregated
        summary.setdefault("comparisons", {})["generalization"] = _save_stage_comparisons(
            "generalization", aggregated, results_dir
        )

    if "noise" in stage_names:
        rows = []
        episodes_all = []
        noise_levels = (0.0, 0.05) if smoke else base.evaluation.noise_levels
        for run in ("A", "D"):
            config = method_config(run)
            for seed in seeds:
                model_path = _ensure_model(run, config, seed, runs_dir, steps, skip_train)
                if not model_path.exists():
                    continue
                for noise in noise_levels:
                    run_rows, run_episodes = _evaluate_run(
                        "noise", run, config, seed, model_path, episodes,
                        ("brake", "cutin", "density"), noise=noise,
                    )
                    rows.extend(run_rows)
                    episodes_all.extend(run_episodes)
        save_episodes_csv(results_dir / "noise" / "episodes.csv", episodes_all)
        save_summary_rows(results_dir / "noise" / "summary.csv", rows)
        aggregated = _aggregate_rows(rows)
        save_summary_rows(results_dir / "noise" / "aggregate.csv", aggregated)
        write_json(results_dir / "noise" / "aggregate.json", {"rows": aggregated})
        _plot_noise(aggregated, results_dir / "noise" / "noise.png")
        summary["stages"]["noise"] = aggregated
        summary.setdefault("comparisons", {})["noise"] = _save_stage_comparisons(
            "noise", aggregated, results_dir
        )

    if "sensitivity" in stage_names:
        aggregate = _run_sensitivity_stage(
            seeds, base, runs_dir, results_dir, episodes, steps, skip_train
        )
        summary["stages"]["sensitivity"] = aggregate
        summary.setdefault("comparisons", {})["sensitivity"] = _save_stage_comparisons(
            "sensitivity", aggregate, results_dir
        )

    _write_training_outputs(runs_dir, results_dir)
    write_json(results_dir / "experiment_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the risk-adaptive driving experiments.")
    parser.add_argument("--stage", default="all", choices=["all", "ablation", "threshold", "algorithm", "generalization", "noise", "sensitivity"])
    parser.add_argument("--stages", default=None, help="Comma-separated stages, overrides --stage")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--results", default="results")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()
    stages = tuple(part.strip() for part in (args.stages or args.stage).split(",") if part.strip())
    seeds = tuple(int(part) for part in args.seeds.split(",") if part.strip())
    summary = run_experiments(
        stages,
        seeds,
        args.runs,
        args.results,
        episodes=args.episodes,
        steps=args.steps,
        smoke=args.smoke,
        skip_train=args.skip_train,
    )
    print(json.dumps({key: len(value) for key, value in summary["stages"].items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

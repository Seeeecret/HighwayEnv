"""Episode-level metrics, confidence intervals and cross-seed aggregation."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .config import N_ACTIONS
from .utils import wilson_interval


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return float(np.mean(values)) if values else 0.0


def summarize_episodes(episodes: list[dict[str, Any]], label: str = "all") -> dict[str, Any]:
    if not episodes:
        return {
            "label": label,
            "episodes": 0,
            "collision_rate": 0.0,
            "dangerous_rate": 0.0,
            "avg_speed": 0.0,
            "avg_distance": 0.0,
            "avg_return": 0.0,
            "avg_base_return": 0.0,
            "lane_changes_per_episode": 0.0,
            "screening_rate": 0.0,
            "intervention_rate": 0.0,
            "fallback_rate": 0.0,
            "replacement_rate": 0.0,
            "decision_latency_ms": 0.0,
            "policy_forward_ms": 0.0,
            "risk_compute_ms": 0.0,
            "prediction_precision": 0.0,
            "prediction_recall": 0.0,
            "prediction_false_positive_rate": 0.0,
            "prediction_false_negative_rate": 0.0,
            "avg_min_ttc": 0.0,
            "collision_wilson_low": 0.0,
            "collision_wilson_high": 0.0,
            "decisions": 0,
        }
    count = len(episodes)
    collisions = int(sum(int(episode["collision"]) for episode in episodes))
    dangerous = int(sum(int(episode["dangerous"]) for episode in episodes))
    decisions = int(sum(int(episode["decisions"]) for episode in episodes))
    screening = int(sum(int(episode.get("screening", 0)) for episode in episodes))
    interventions = int(sum(int(episode.get("interventions", 0)) for episode in episodes))
    fallbacks = int(sum(int(episode["fallback"]) for episode in episodes))
    replacements = int(sum(int(episode["replaced"]) for episode in episodes))
    blocked_counts = np.zeros(N_ACTIONS, dtype=float)
    for episode in episodes:
        for action, occurrences in enumerate(episode.get("blocked_counts") or []):
            if action < N_ACTIONS:
                blocked_counts[action] += float(occurrences)
    latent_sum = float(sum(float(episode["latency_sum_ms"]) for episode in episodes))
    agent_latent_sum = float(sum(float(episode.get("agent_latency_sum_ms", 0.0)) for episode in episodes))
    risk_latent_sum = float(sum(float(episode.get("risk_latency_sum_ms", 0.0)) for episode in episodes))
    tp = int(sum(int(episode["tp"]) for episode in episodes))
    fp = int(sum(int(episode["fp"]) for episode in episodes))
    fn = int(sum(int(episode["fn"]) for episode in episodes))
    tn = int(sum(int(episode["tn"]) for episode in episodes))
    low, high = wilson_interval(collisions, count)
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    fpr = fp / (fp + tn) if fp + tn > 0 else 0.0
    fnr = fn / (fn + tp) if fn + tp > 0 else 0.0
    min_ttcs = [float(episode["min_ttc"]) for episode in episodes if math.isfinite(float(episode["min_ttc"]))]
    return {
        "label": label,
        "episodes": count,
        "decisions": decisions,
        "collision_rate": collisions / count,
        "collision_count": collisions,
        "collision_wilson_low": low,
        "collision_wilson_high": high,
        "dangerous_rate": dangerous / count,
        "avg_speed": _mean(episode["avg_speed"] for episode in episodes),
        "avg_distance": _mean(episode.get("distance", 0.0) for episode in episodes),
        "avg_return": _mean(episode["return"] for episode in episodes),
        "avg_base_return": _mean(
            episode.get("base_return", episode["return"]) for episode in episodes
        ),
        "lane_changes_per_episode": _mean(episode["lane_changes"] for episode in episodes),
        "screening_rate": screening / decisions if decisions else 0.0,
        "intervention_rate": interventions / decisions if decisions else 0.0,
        "fallback_rate": fallbacks / decisions if decisions else 0.0,
        "replacement_rate": replacements / decisions if decisions else 0.0,
        "decision_latency_ms": latent_sum / decisions if decisions else 0.0,
        "policy_forward_ms": agent_latent_sum / decisions if decisions else 0.0,
        "risk_compute_ms": risk_latent_sum / decisions if decisions else 0.0,
        "prediction_precision": precision,
        "prediction_recall": recall,
        "prediction_false_positive_rate": fpr,
        "prediction_false_negative_rate": fnr,
        "prediction_tp": tp,
        "prediction_fp": fp,
        "prediction_fn": fn,
        "prediction_tn": tn,
        "avg_min_ttc": _mean(min_ttcs),
        **{
            f"blocked_action_{action}_rate": float(blocked_counts[action]) / decisions
            if decisions
            else 0.0
            for action in range(N_ACTIONS)
        },
    }


def summarize_by_scenario(episodes: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    scenarios = sorted({episode["scenario"] for episode in episodes})
    return {
        scenario: summarize_episodes(
            [episode for episode in episodes if episode["scenario"] == scenario],
            label=scenario,
        )
        for scenario in scenarios
    }


def aggregate_runs(runs: list[dict[str, Any]], metrics: list[str] | None = None) -> dict[str, Any]:
    if not runs:
        return {}
    metrics = metrics or [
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
    ]
    result: dict[str, Any] = {"runs": len(runs)}
    for metric in metrics:
        values = [float(run.get(metric, 0.0)) for run in runs]
        result[metric] = float(np.mean(values))
        result[f"{metric}_std"] = float(np.std(values, ddof=0))
        result[f"{metric}_values"] = values
    return result


def relative_change(baseline: float, value: float) -> float:
    if abs(baseline) < 1e-9:
        return 0.0
    return (value - baseline) / abs(baseline)


def save_episodes_csv(path: str | Path, episodes: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not episodes:
        path.write_text("", encoding="utf-8")
        return
    fields = list(episodes[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for episode in episodes:
            writer.writerow({key: episode.get(key) for key in fields})


def save_summary_rows(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

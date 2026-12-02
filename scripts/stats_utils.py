"""Hierarchical bootstrap and ranking metrics shared by the analyses."""
from __future__ import annotations

import math
from typing import Any, Callable, Iterable

import numpy as np

T_CRIT_95_DF4 = 2.7764451051977987


def roc_auc(y: np.ndarray, score: np.ndarray) -> float:
    """Rank-based ROC-AUC with average ranks for tied scores."""
    y = np.asarray(y, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    positives = int(y.sum())
    negatives = int(y.size - positives)
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    sorted_score = score[order]
    ranks = np.empty(score.size, dtype=np.float64)
    index = 0
    while index < score.size:
        end = index + 1
        while end < score.size and sorted_score[end] == sorted_score[index]:
            end += 1
        average_rank = 0.5 * (index + 1 + end)
        ranks[order[index:end]] = average_rank
        index = end
    rank_sum = float(ranks[y == 1].sum())
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def pr_auc(y: np.ndarray, score: np.ndarray) -> float:
    """Average precision with tied scores grouped into one threshold."""
    y = np.asarray(y, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    positives = int(y.sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-score, kind="mergesort")
    score_sorted = score[order]
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    # Keep the last index of each distinct score block.
    last = np.r_[np.where(np.diff(score_sorted) != 0)[0], score.size - 1]
    precision = tp[last] / np.maximum(tp[last] + fp[last], 1)
    recall = tp[last] / positives
    recall_prev = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - recall_prev) * precision))


def recall_fpr(y: np.ndarray, pred: np.ndarray) -> tuple[float, float, int, int, int, int]:
    y = np.asarray(y, dtype=np.int64)
    pred = np.asarray(pred, dtype=bool)
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    recall = tp / (tp + fn) if tp + fn else float("nan")
    fpr = fp / (fp + tn) if fp + tn else float("nan")
    return recall, fpr, tp, fp, fn, tn


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    denominator = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, centre - margin), min(1.0, centre + margin)


def seed_mean_t_interval(values: Iterable[float]) -> tuple[float, float, float]:
    values = np.asarray([value for value in values if np.isfinite(value)], dtype=float)
    if values.size == 0:
        return 0.0, 0.0, 0.0
    mean = float(values.mean())
    if values.size < 2:
        return mean, mean, mean
    sd = float(values.std(ddof=1))
    half = T_CRIT_95_DF4 * sd / math.sqrt(values.size) if values.size == 5 else 1.96 * sd / math.sqrt(values.size)
    return mean, mean - half, mean + half


# ---------------------------------------------------------------------------
# Episode-level hierarchical bootstrap
# ---------------------------------------------------------------------------

METRIC_SPECS: dict[str, tuple[str, ...]] = {
    "collision_rate": ("mean", "collision"),
    "dangerous_rate": ("mean", "dangerous"),
    "avg_speed": ("mean", "avg_speed"),
    "avg_return": ("mean", "return"),
    "avg_base_return": ("mean", "base_return"),
    "avg_distance": ("mean", "distance"),
    "lane_changes_per_episode": ("mean", "lane_changes"),
    "avg_min_ttc": ("nanmean", "min_ttc"),
    "decision_latency_ms": ("mean", "decision_latency_ms"),
    "policy_forward_ms": ("mean", "policy_forward_ms"),
    "risk_compute_ms": ("mean", "risk_compute_ms"),
    "screening_rate": ("ratio", "screening", "decisions"),
    "intervention_rate": ("ratio", "interventions", "decisions"),
    "fallback_rate": ("ratio", "fallback", "decisions"),
    "replacement_rate": ("ratio", "replaced", "decisions"),
    "prediction_precision": ("ratio", "tp", "tp+fp"),
    "prediction_recall": ("ratio", "tp", "tp+fn"),
    "prediction_false_positive_rate": ("ratio", "fp", "fp+tn"),
}


def _value(row: dict[str, Any], key: str) -> float:
    if key == "tp+fp":
        return float(row["tp"]) + float(row["fp"])
    if key == "tp+fn":
        return float(row["tp"]) + float(row["fn"])
    if key == "fp+tn":
        return float(row["fp"]) + float(row["tn"])
    value = row.get(key, 0.0)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def build_label_data(
    rows: list[dict[str, Any]],
    episode_key: Callable[[dict[str, Any]], tuple[Any, ...]],
    seed_key: Callable[[dict[str, Any]], int],
) -> dict[str, Any]:
    """Group episode rows into per-seed aligned arrays for each metric."""
    grouped: dict[int, dict[tuple[Any, ...], dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(seed_key(row), {})[episode_key(row)] = row
    seeds = sorted(grouped)
    key_lists = [sorted(grouped[seed]) for seed in seeds]
    for keys in key_lists[1:]:
        if keys != key_lists[0]:
            raise ValueError("episode keys are not aligned across training seeds")
    metrics: dict[str, dict[str, Any]] = {}
    for name, spec in METRIC_SPECS.items():
        kind = spec[0]
        if kind in {"mean", "nanmean"}:
            arrays = [
                np.asarray([_value(grouped[seed][key], spec[1]) for key in key_lists[0]], dtype=float)
                for seed in seeds
            ]
        else:
            numerators = [
                np.asarray([_value(grouped[seed][key], spec[1]) for key in key_lists[0]], dtype=float)
                for seed in seeds
            ]
            denominators = [
                np.asarray([_value(grouped[seed][key], spec[2]) for key in key_lists[0]], dtype=float)
                for seed in seeds
            ]
            arrays = (numerators, denominators)
        metrics[name] = {"kind": kind, "arrays": arrays}
    return {
        "seeds": seeds,
        "episode_keys": key_lists[0],
        "metrics": metrics,
        "n_episodes_per_seed": len(key_lists[0]),
    }


def _metric_from_slot(data: dict[str, Any], metric: str, seed_slot: int, indices: np.ndarray) -> float:
    spec = data["metrics"][metric]
    arrays = spec["arrays"]
    if spec["kind"] in {"mean", "nanmean"}:
        values = arrays[seed_slot][indices]
        if spec["kind"] == "nanmean":
            finite = values[np.isfinite(values)]
            return float(finite.mean()) if finite.size else float("nan")
        return float(values.mean())
    numerators, denominators = arrays
    denominator = float(numerators[seed_slot][indices].sum())
    base = float(denominators[seed_slot][indices].sum())
    return denominator / base if base > 0 else float("nan")


def label_summary(
    data: dict[str, Any],
    metrics: Iterable[str],
    n_boot: int = 2000,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    rng = rng or np.random.default_rng(20261025)
    seeds = data["seeds"]
    n_seeds = len(seeds)
    result: dict[str, Any] = {"seeds": seeds, "n_episodes_per_seed": data["n_episodes_per_seed"]}
    for metric in metrics:
        per_seed = []
        for seed_slot in range(n_seeds):
            indices = np.arange(data["n_episodes_per_seed"])
            per_seed.append(_metric_from_slot(data, metric, seed_slot, indices))
        point = float(np.nanmean(per_seed))
        samples = []
        for _ in range(n_boot):
            slots = rng.integers(0, n_seeds, size=n_seeds)
            slot_values = []
            for slot in slots:
                indices = rng.integers(0, data["n_episodes_per_seed"], size=data["n_episodes_per_seed"])
                value = _metric_from_slot(data, metric, int(slot), indices)
                if np.isfinite(value):
                    slot_values.append(value)
            if slot_values:
                samples.append(float(np.mean(slot_values)))
        low, high = (np.percentile(samples, [2.5, 97.5]).tolist() if samples else [float("nan")] * 2)
        mean_t, t_low, t_high = seed_mean_t_interval(per_seed)
        result[metric] = {
            "mean": point,
            "ci_low": float(low),
            "ci_high": float(high),
            "seed_values": per_seed,
            "seed_mean": mean_t,
            "seed_t_low": t_low,
            "seed_t_high": t_high,
            "seed_sd": float(np.nanstd(per_seed, ddof=1)) if n_seeds > 1 else 0.0,
        }
    return result


def paired_difference(
    data_a: dict[str, Any],
    data_b: dict[str, Any],
    metrics: Iterable[str],
    n_boot: int = 2000,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Difference A - B with identical seed/episode resampling."""
    if data_a["seeds"] != data_b["seeds"]:
        raise ValueError("training seeds differ")
    rng = rng or np.random.default_rng(20261026)
    seeds = data_a["seeds"]
    n_seeds = len(seeds)
    n_episodes = data_a["n_episodes_per_seed"]
    result: dict[str, Any] = {"seeds": seeds, "n_episodes_per_seed": n_episodes}
    for metric in metrics:
        per_seed = []
        for seed_slot in range(n_seeds):
            indices = np.arange(n_episodes)
            per_seed.append(
                _metric_from_slot(data_a, metric, seed_slot, indices)
                - _metric_from_slot(data_b, metric, seed_slot, indices)
            )
        point = float(np.nanmean(per_seed))
        samples = []
        for _ in range(n_boot):
            slots = rng.integers(0, n_seeds, size=n_seeds)
            slot_values = []
            for slot in slots:
                indices = rng.integers(0, n_episodes, size=n_episodes)
                a = _metric_from_slot(data_a, metric, int(slot), indices)
                b = _metric_from_slot(data_b, metric, int(slot), indices)
                if np.isfinite(a) and np.isfinite(b):
                    slot_values.append(a - b)
            if slot_values:
                samples.append(float(np.mean(slot_values)))
        low, high = (np.percentile(samples, [2.5, 97.5]).tolist() if samples else [float("nan")] * 2)
        mean_t, t_low, t_high = seed_mean_t_interval(per_seed)
        result[metric] = {
            "difference": point,
            "ci_low": float(low),
            "ci_high": float(high),
            "seed_values": per_seed,
            "seed_mean": mean_t,
            "seed_t_low": t_low,
            "seed_t_high": t_high,
            "same_direction": int(sum(1 for value in per_seed if value > 0)),
        }
    return result

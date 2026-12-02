"""Shared geometry, TTC and serialization helpers."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from highway_env.road.road import LaneIndex, Road
from highway_env.vehicle.kinematics import Vehicle

from .config import ACTION_LABELS


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def seed_in_range(rng: np.random.Generator, bounds: tuple[int, int]) -> int:
    low, high = bounds
    return int(rng.integers(low, high + 1))


def action_label(action: int) -> str:
    return ACTION_LABELS.get(int(action), str(action))


def smoothstep(t: float) -> float:
    t = float(np.clip(t, 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def lane_index_for(road: Road, lane_id: int, ego_lane: LaneIndex | None = None) -> LaneIndex | None:
    if ego_lane is None:
        raise ValueError("ego_lane must be provided for lane lookup")
    start, end = ego_lane[0], ego_lane[1]
    lanes = road.network.graph.get(start, {}).get(end, [])
    if 0 <= lane_id < len(lanes):
        return (start, end, lane_id)
    return None


def neighbours(road: Road, vehicle: Vehicle, lane_index: LaneIndex | None = None):
    try:
        return road.neighbour_vehicles(vehicle, lane_index)
    except (KeyError, ValueError):
        return None, None


def lane_gap(ego: Vehicle, other: Vehicle | None) -> float:
    if other is None:
        return math.inf
    return float(ego.lane_distance_to(other))


def time_to_collision(gap: float, ego_speed: float, other_speed: float) -> float:
    """TTC for a same-lane front vehicle; infinity when not approaching."""
    closing = float(ego_speed) - float(other_speed)
    if gap > 0 and closing > 1e-6:
        return gap / closing
    return math.inf


def min_front_ttc(ego: Vehicle, lane_indices: Iterable[LaneIndex]) -> float:
    """Minimum TTC to front vehicles in the given lanes (ground truth)."""
    best = math.inf
    for lane_index in lane_indices:
        if lane_index is None:
            continue
        front, _ = neighbours(ego.road, ego, lane_index)
        if front is None:
            continue
        gap = ego.lane_distance_to(front)
        best = min(best, time_to_collision(gap, ego.speed, front.speed))
    return best


def current_lane_indices(ego: Vehicle) -> list[LaneIndex]:
    indices = [ego.lane_index]
    if getattr(ego, "target_lane_index", None) is not None:
        indices.append(ego.target_lane_index)
    return list(dict.fromkeys(indices))


def front_vehicles(ego: Vehicle) -> list[Vehicle]:
    vehicles = []
    for lane_index in current_lane_indices(ego):
        front, _ = neighbours(ego.road, ego, lane_index)
        if front is not None:
            vehicles.append(front)
    return vehicles


def local_slot_vehicles(ego: Vehicle) -> list[list[tuple[Vehicle, float, float, float, float]]]:
    """Group nearby vehicles into 6 slots: lane-1/current/lane+1 x front/rear.

    Each item is (vehicle, longitudinal_distance, lateral_offset, dv_long, dv_lat),
    where longitudinal distance is positive ahead of the ego vehicle.
    """
    slots: list[list[tuple[Vehicle, float, float, float, float]]] = [[] for _ in range(6)]
    if ego.lane is None:
        return slots
    ego_long, ego_lat = ego.lane.local_coordinates(ego.position)
    lane_heading = ego.lane.heading_at(ego_long)
    direction = np.array([np.cos(lane_heading), np.sin(lane_heading)])
    normal = np.array([-np.sin(lane_heading), np.cos(lane_heading)])
    ego_lane_id = ego.lane_index[2]
    for other in ego.road.vehicles:
        if other is ego:
            continue
        long, lat = ego.lane.local_coordinates(other.position)
        dx = long - ego_long
        dy = lat - ego_lat
        if dx < -60.0 or dx > 120.0 or abs(dy) > 6.0:
            continue
        other_lane_id = other.lane_index[2] if other.lane_index is not None else ego_lane_id
        lane_delta = int(np.clip(other_lane_id - ego_lane_id, -1, 1))
        slot = lane_delta + 1
        slot_index = 2 * slot + (0 if dx >= 0 else 1)
        relative_velocity = other.velocity - ego.velocity
        dv_long = float(np.dot(relative_velocity, direction))
        dv_lat = float(np.dot(relative_velocity, normal))
        slots[slot_index].append((other, dx, dy, dv_long, dv_lat))
    for slot in slots:
        front = [entry for entry in slot if entry[1] >= 0]
        rear = [entry for entry in slot if entry[1] < 0]
        ordered: list[tuple[Vehicle, float, float, float, float]] = []
        if front:
            ordered.append(min(front, key=lambda entry: entry[1]))
        if rear:
            ordered.append(max(rear, key=lambda entry: entry[1]))
        slot[:] = ordered
    return slots


def to_jsonable(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    return value


def write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    denominator = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, centre - margin), min(1.0, centre + margin)

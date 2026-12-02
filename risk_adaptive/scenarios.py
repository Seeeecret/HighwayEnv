"""Parameterized traffic scenarios and event vehicles."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from highway_env.road.road import LaneIndex
from highway_env.vehicle.behavior import IDMVehicle
from highway_env.vehicle.kinematics import Vehicle

from .config import ScenarioConfig


@dataclass
class ScenarioSpec:
    name: str
    split: str
    density: str
    behavior: str = "default"
    params: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "split": self.split,
            "density": self.density,
            "behavior": self.behavior,
            "params": dict(self.params),
        }


class BrakingIDMVehicle(IDMVehicle):
    """IDM vehicle that executes a hard braking event after a trigger time."""

    def __init__(self, *args, brake_strength: float = 5.0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.brake_strength = float(brake_strength)
        self.event_active = False
        self.ACC_MAX = max(self.ACC_MAX, self.brake_strength + 1.0)

    def acceleration(self, ego_vehicle, front_vehicle=None, rear_vehicle=None):
        if self.event_active:
            if self.speed <= 0.3:
                return 0.0
            return -self.brake_strength
        return super().acceleration(ego_vehicle, front_vehicle, rear_vehicle)


class CutInIDMVehicle(IDMVehicle):
    """IDM vehicle that forces a lane change into a designated lane."""

    def __init__(self, *args, cut_in_lane: int = 1, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.cut_in_lane = int(cut_in_lane)
        self.event_active = False

    def act(self, action=None):
        if self.event_active:
            self.enable_lane_change = False
            self.target_lane_index = (
                self.lane_index[0],
                self.lane_index[1],
                self.cut_in_lane,
            )
        super().act(action)


def _sample(rng: np.random.Generator, bounds: tuple[float, float]) -> float:
    low, high = bounds
    return float(rng.uniform(low, high))


def _apply_behavior(vehicle: IDMVehicle, behavior: str, rng: np.random.Generator) -> None:
    vehicle.DELTA = float(rng.uniform(*vehicle.DELTA_RANGE))
    if behavior == "aggressive":
        vehicle.TIME_WANTED = 1.0
        vehicle.DISTANCE_WANTED = 8.0
        vehicle.POLITENESS = 0.0
        vehicle.LANE_CHANGE_MIN_ACC_GAIN = 0.1
        vehicle.LANE_CHANGE_MAX_BRAKING_IMPOSED = 3.0
    elif behavior == "conservative":
        vehicle.TIME_WANTED = 2.0
        vehicle.DISTANCE_WANTED = 13.0
        vehicle.POLITENESS = 0.5
        vehicle.LANE_CHANGE_MIN_ACC_GAIN = 0.4
        vehicle.LANE_CHANGE_MAX_BRAKING_IMPOSED = 1.5


def _lane_index(env, lane_id: int) -> LaneIndex:
    start = next(iter(env.road.network.graph))
    end = next(iter(env.road.network.graph[start]))
    return (start, end, lane_id)


def _spawn(
    env,
    lane_index: LaneIndex,
    s: float,
    speed: float,
    vehicle_cls=IDMVehicle,
    target_speed: float | None = None,
    **kwargs,
):
    lane = env.road.network.get_lane(lane_index)
    s = float(np.clip(s, 2.0, lane.length - 10.0))
    vehicle = vehicle_cls(
        env.road,
        lane.position(s, 0.0),
        lane.heading_at(s),
        max(0.0, speed),
        target_lane_index=lane_index,
        target_speed=target_speed if target_speed is not None else max(5.0, speed),
        **kwargs,
    )
    return vehicle


def _overlaps(s: float, occupied: list[float], min_gap: float) -> bool:
    return any(abs(s - other) < min_gap for other in occupied)


def _background(
    env,
    spec: ScenarioSpec,
    rng: np.random.Generator,
    count: int,
    exclude: dict[int, list[tuple[float, float]]],
    enable_lane_change: bool,
) -> list[Vehicle]:
    lanes_count = int(env.config["lanes_count"])
    lane_indices = [_lane_index(env, lane_id) for lane_id in range(lanes_count)]
    per_lane: list[list[float]] = [[] for _ in range(lanes_count)]
    vehicles: list[Vehicle] = []
    min_gap = 22.0 if spec.density == "low" else (16.0 if spec.density == "mid" else 12.0)
    region_length = float(env.scenario_config.region_length)
    attempts = 0
    while len(vehicles) < count and attempts < count * 80:
        attempts += 1
        lane_id = int(rng.integers(0, lanes_count))
        lane = env.road.network.get_lane(lane_indices[lane_id])
        s = float(rng.uniform(5.0, min(region_length, lane.length - 20.0)))
        if _overlaps(s, per_lane[lane_id], min_gap):
            continue
        if any(low <= s <= high for low, high in exclude.get(lane_id, [])):
            continue
        speed = float(rng.uniform(19.0, 30.0))
        vehicle = _spawn(
            env,
            lane_indices[lane_id],
            s,
            speed,
            target_speed=float(rng.uniform(20.0, 30.0)),
        )
        vehicle.enable_lane_change = enable_lane_change
        _apply_behavior(vehicle, spec.behavior, rng)
        per_lane[lane_id].append(s)
        vehicles.append(vehicle)
    return vehicles


def _protocol_split(split: str) -> str:
    if split in {"train", "val", "test"}:
        return split
    if split in {"final", "prediction"}:
        return "test"
    return "train"


def build_scenario(env, spec: ScenarioSpec) -> tuple[Vehicle, list[Vehicle], dict[str, Any]]:
    """Create the ego vehicle, traffic and event metadata for one episode."""
    rng = env.np_random
    scfg: ScenarioConfig = env.scenario_config
    protocol_split = _protocol_split(spec.split)
    ego_lane_id = int(scfg.ego_lane)
    ego_s = float(scfg.ego_start_s)
    ego_speed = float(scfg.ego_speed)
    lanes_count = int(env.config["lanes_count"])
    ego_lane_index = _lane_index(env, ego_lane_id)

    ego = env.action_type.vehicle_class(
        env.road,
        env.road.network.get_lane(ego_lane_index).position(ego_s, 0),
        env.road.network.get_lane(ego_lane_index).heading_at(ego_s),
        ego_speed,
    )
    ego.target_speed = ego_speed

    density_key = protocol_split if protocol_split in scfg.densities else "train"
    if spec.name == "density":
        spec.density = "high"
    count = int(scfg.densities[density_key][spec.density])
    count = max(0, count - 1)

    exclude: dict[int, list[tuple[float, float]]] = {}
    extra_vehicles: list[Vehicle] = []
    event_meta: dict[str, Any] = {"name": spec.name}
    enable_lane_change = True
    # Never spawn background traffic on top of the ego vehicle.
    exclude[ego_lane_id] = [(ego_s - 30.0, ego_s + 30.0)]

    if spec.name == "brake":
        ranges = scfg.brake_ranges[protocol_split]
        gap = _sample(rng, ranges["gap"])
        trigger = _sample(rng, ranges["trigger"])
        strength = _sample(rng, ranges["brake"])
        dv = _sample(rng, ranges["dv"])
        exclude[ego_lane_id].append((ego_s + 2.0, ego_s + gap + 90.0))
        enable_lane_change = False
        event = _spawn(
            env,
            ego_lane_index,
            ego_s + gap,
            ego_speed + dv,
            vehicle_cls=BrakingIDMVehicle,
            target_speed=ego_speed + dv,
            brake_strength=strength,
        )
        event.brake_at = float(trigger)
        event.event_meta = {"type": "brake", "trigger": trigger, "strength": strength, "gap": gap}
        extra_vehicles.append(event)
        event_meta.update({"type": "brake", "gap": gap, "trigger": trigger, "strength": strength})
    elif spec.name == "cutin":
        ranges = scfg.cutin_ranges[protocol_split]
        gap = _sample(rng, ranges["gap"])
        dv = _sample(rng, ranges["dv"])
        trigger = _sample(rng, ranges["trigger"])
        cut_lane = 2 if ego_lane_id + 1 < lanes_count else ego_lane_id - 1
        cut_lane_index = _lane_index(env, cut_lane)
        exclude[ego_lane_id].append((ego_s - 10.0, ego_s + gap + 50.0))
        exclude.setdefault(cut_lane, []).append((ego_s + gap - 35.0, ego_s + gap + 35.0))
        enable_lane_change = False
        event = _spawn(
            env,
            cut_lane_index,
            ego_s + gap,
            max(8.0, ego_speed - dv),
            vehicle_cls=CutInIDMVehicle,
            target_speed=max(8.0, ego_speed - dv),
            cut_in_lane=ego_lane_id,
        )
        event.cut_in_at = float(trigger)
        event.event_meta = {"type": "cutin", "trigger": trigger, "gap": gap, "dv": dv}
        extra_vehicles.append(event)
        event_meta.update({"type": "cutin", "gap": gap, "trigger": trigger, "dv": dv})
    elif spec.name == "normal":
        enable_lane_change = True
    elif spec.name == "density":
        enable_lane_change = True
    else:
        raise ValueError(f"Unknown scenario {spec.name!r}")

    traffic = _background(env, spec, rng, count, exclude, enable_lane_change)
    vehicles = traffic + extra_vehicles
    event_meta["density"] = spec.density
    event_meta["count"] = len(vehicles)
    event_meta["traffic_behavior"] = spec.behavior
    return ego, vehicles, event_meta


def update_events(env, time: float) -> None:
    for vehicle in env.road.vehicles:
        if vehicle is env.vehicle:
            continue
        brake_at = getattr(vehicle, "brake_at", None)
        if brake_at is not None and time >= brake_at:
            vehicle.event_active = True
        cut_in_at = getattr(vehicle, "cut_in_at", None)
        if cut_in_at is not None and time >= cut_in_at:
            vehicle.event_active = True

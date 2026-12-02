"""Short-horizon multi-factor risk prediction with CV/CA uncertainty."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from highway_env.vehicle.kinematics import Vehicle

from ..config import RiskConfig
from ..utils import action_label


@dataclass(frozen=True)
class VehicleSnapshot:
    """Surrounding-vehicle state as reconstructed from the policy observation."""

    key: int
    position: np.ndarray
    speed: float
    heading: float
    acceleration: float = 0.0


class RiskPredictor:
    """Evaluate candidate actions with four normalized risk components.

    The predictor rolls the ego vehicle forward with a kinematic approximation of
    each meta-action, predicts surrounding vehicles under constant-velocity (CV)
    and constant-acceleration (CA) assumptions, and aggregates TTC, gap, rear and
    lateral-conflict risks.  CV/CA disagreement yields the uncertainty term U and
    local traffic occupancy yields the density term D used by the dynamic filter.
    Surrounding vehicles are rebuilt from the current policy observation, so under
    observation noise the predictor never sees a cleaner state than the agent.
    """

    def __init__(self, config: RiskConfig) -> None:
        self.config = config
        self.times = np.arange(1, config.steps + 1, dtype=np.float32) * config.dt

    def evaluate(self, env, noise: float = 0.0) -> dict[str, Any]:
        ego: Vehicle = env.vehicle
        legal = sorted(int(action) for action in env.action_type.get_available_actions())
        if ego is None or ego.lane is None:
            return self._empty_report(legal)

        vehicles = self._snapshots(env, ego, noise)
        predictions_cv = {vehicle.key: self._predict_other(vehicle, constant_acceleration=False)
                          for vehicle in vehicles}
        predictions_ca = {vehicle.key: self._predict_other(vehicle, constant_acceleration=True)
                          for vehicle in vehicles}

        actions: dict[int, dict[str, Any]] = {}
        for action in legal:
            label = action_label(action)
            ego_positions, ego_speeds = self._predict_ego(ego, label)
            cv = self._aggregate(ego_positions, ego_speeds, vehicles, predictions_cv, label)
            ca = self._aggregate(ego_positions, ego_speeds, vehicles, predictions_ca, label)
            total_cv = self._weighted(cv)
            total_ca = self._weighted(ca)
            actions[action] = {
                "label": label,
                "risk": total_cv,
                "risk_ca": total_ca,
                "components": [float(value) for value in cv],
                "trajectory": ego_positions,
                "speeds": ego_speeds,
            }

        density = self._density(ego, vehicles)
        if actions:
            disagreement = np.mean(
                [abs(entry["risk"] - entry["risk_ca"]) for entry in actions.values()]
            )
            uncertainty = float(np.clip(disagreement / self.config.uncertainty_scale, 0.0, 1.0))
        else:
            uncertainty = 0.0

        min_ttc = math.inf
        for entry in actions.values():
            min_ttc = min(min_ttc, entry["components"][0])
        return {
            "actions": actions,
            "legal": legal,
            "density": density,
            "uncertainty": uncertainty,
            "min_ttc_risk": self._ttc_risk_from_component(min_ttc),
        }

    def evaluate_action(self, env, action: int, noise: float = 0.0) -> dict[str, Any] | None:
        report = self.evaluate(env, noise=noise)
        return report["actions"].get(int(action))

    def _snapshots(self, env, ego: Vehicle, noise: float) -> list[VehicleSnapshot]:
        """Reconstruct surrounding vehicles from the policy's observation cache.

        Observed vehicles reuse the exact disturbed relative state that produced
        the policy input, so the predictor cannot access a cleaner state.  The
        fallback path (no observation has been built, e.g. direct API use) still
        perturbs true states before using them whenever ``noise > 0``.
        """
        cache = getattr(env, "_obs_noise_cache", None) or {}
        accel_cache = getattr(env, "_obs_accel_cache", None) or {}
        observed_only = bool(getattr(env, "_obs_cache_valid", False))

        ego_long, ego_lat = ego.lane.local_coordinates(ego.position)
        heading = float(ego.lane.heading_at(ego_long))
        direction = np.array([np.cos(heading), np.sin(heading)], dtype=np.float32)
        normal = np.array([-direction[1], direction[0]], dtype=np.float32)
        rng = getattr(env, "_obs_rng", None) or getattr(env, "np_random", None)
        position_scale = float(env.config.get("position_noise", 100.0))
        speed_scale = float(env.config.get("speed_noise", 20.0))

        snapshots: list[VehicleSnapshot] = []
        for vehicle in env.road.vehicles:
            if vehicle is ego:
                continue
            observed = cache.get(id(vehicle))
            if observed is not None:
                dx, dy, dv_long, _ = observed
                acceleration = float(accel_cache.get(id(vehicle), 0.0))
            elif observed_only:
                continue
            else:
                long, lat = ego.lane.local_coordinates(vehicle.position)
                dx, dy = long - ego_long, lat - ego_lat
                relative = vehicle.velocity - ego.velocity
                dv_long = float(np.dot(relative, direction))
                if noise > 0 and rng is not None:
                    dx += float(rng.normal(0.0, position_scale * noise))
                    dy += float(rng.normal(0.0, 6.0 * noise))
                    dv_long += float(rng.normal(0.0, speed_scale * noise))
                acceleration = 0.0

            position = ego.position + dx * direction + dy * normal
            if float(np.linalg.norm(position - ego.position)) > 160.0:
                continue
            snapshots.append(
                VehicleSnapshot(
                    key=id(vehicle),
                    position=position.astype(np.float32),
                    speed=max(0.0, float(ego.speed + dv_long)),
                    heading=heading,
                    acceleration=acceleration,
                )
            )
        return snapshots

    def _predict_ego(self, ego: Vehicle, label: str) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.config
        lane = ego.lane
        s0, lat0 = lane.local_coordinates(ego.position)
        lane_id = ego.lane_index[2]
        target_lat = lat0
        acceleration = 0.0
        lane_change = label in {"LANE_LEFT", "LANE_RIGHT"}
        if label == "LANE_LEFT":
            target_lat = lat0 - 4.0
        elif label == "LANE_RIGHT":
            target_lat = lat0 + 4.0
        elif label == "FASTER":
            acceleration = cfg.fast_acceleration
        elif label == "SLOWER":
            acceleration = cfg.slow_acceleration
        speeds = np.clip(ego.speed + acceleration * self.times, 0.0, Vehicle.MAX_SPEED)
        if acceleration != 0.0:
            s = s0 + ego.speed * self.times + 0.5 * acceleration * self.times ** 2
        else:
            s = s0 + ego.speed * self.times
        if lane_change:
            fraction = np.clip(self.times / cfg.lane_change_duration, 0.0, 1.0)
            smooth = fraction * fraction * (3.0 - 2.0 * fraction)
            lat = lat0 + (target_lat - lat0) * smooth
        else:
            lat = np.full_like(self.times, lat0)
        positions = np.stack([lane.position(float(s_i), float(lat_i)) for s_i, lat_i in zip(s, lat)])
        return positions.astype(np.float32), speeds.astype(np.float32)

    def _predict_other(
        self, vehicle: VehicleSnapshot, constant_acceleration: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        if constant_acceleration:
            acceleration = float(np.clip(vehicle.acceleration, -8.0, 6.0))
        else:
            acceleration = 0.0
        direction = np.array([np.cos(vehicle.heading), np.sin(vehicle.heading)])
        speeds = np.clip(vehicle.speed + acceleration * self.times, -10.0, Vehicle.MAX_SPEED)
        positions = (
            vehicle.position[None, :]
            + vehicle.speed * self.times[:, None] * direction[None, :]
            + 0.5 * acceleration * (self.times ** 2)[:, None] * direction[None, :]
        )
        return positions.astype(np.float32), speeds.astype(np.float32)

    def _aggregate(
        self,
        ego_positions: np.ndarray,
        ego_speeds: np.ndarray,
        vehicles: list[VehicleSnapshot],
        predictions: dict[int, tuple[np.ndarray, np.ndarray]],
        label: str,
    ) -> np.ndarray:
        cfg = self.config
        if not vehicles:
            return np.zeros(4, dtype=np.float32)
        other_positions = np.stack([predictions[vehicle.key][0] for vehicle in vehicles])
        other_speeds = np.stack([predictions[vehicle.key][1] for vehicle in vehicles])
        other_headings = np.array([vehicle.heading for vehicle in vehicles], dtype=np.float32)

        deltas = np.gradient(ego_positions, axis=0)
        norms = np.linalg.norm(deltas, axis=1)
        norms[norms < 1e-6] = 1.0
        directions = deltas / norms[:, None]
        normals = np.stack([-directions[:, 1], directions[:, 0]], axis=1)
        ego_headings = np.arctan2(directions[:, 1], directions[:, 0])

        relative = other_positions - ego_positions[None, :, :]
        dx = np.einsum("vtc,tc->vt", relative, directions)
        dy = np.einsum("vtc,tc->vt", relative, normals)
        other_speeds_along = other_speeds * np.cos(
            other_headings[:, None] - ego_headings[None, :]
        )

        same_lane = np.abs(dy) < 2.5
        front = same_lane & (dx > 0)
        closing = ego_speeds[None, :] - other_speeds_along
        ttc_valid = front & (closing > 1e-3)
        ttc = np.where(ttc_valid, dx / np.maximum(closing, 1e-3), np.inf)
        ttc_risk = float(
            np.clip(1.0 - np.minimum(ttc, cfg.ttc_threshold) / cfg.ttc_threshold, 0.0, 1.0).max()
        )

        desired_gap = cfg.gap_distance + cfg.gap_time * ego_speeds
        gap_values = (desired_gap[None, :] - dx) / np.maximum(desired_gap[None, :], 1e-3)
        gap_risk = float(np.where(front, np.clip(gap_values, 0.0, 1.0), 0.0).max())

        rear = same_lane & (dx < 0)
        rear_gap_values = (cfg.rear_distance + cfg.rear_time * ego_speeds[None, :] + dx) / np.maximum(
            cfg.rear_distance + cfg.rear_time * ego_speeds[None, :], 1e-3
        )
        rear_gap_risk = np.where(rear, np.clip(rear_gap_values, 0.0, 1.0), 0.0)
        rear_closing = other_speeds_along - ego_speeds[None, :]
        rear_ttc_valid = rear & (rear_closing > 1e-3)
        rear_ttc = np.where(rear_ttc_valid, -dx / np.maximum(rear_closing, 1e-3), np.inf)
        rear_ttc_risk = np.where(
            rear_ttc_valid,
            np.clip(1.0 - np.minimum(rear_ttc, cfg.ttc_threshold) / cfg.ttc_threshold, 0.0, 1.0),
            0.0,
        )
        rear_risk = float(max(rear_gap_risk.max(), rear_ttc_risk.max()))

        lane_change = label in {"LANE_LEFT", "LANE_RIGHT"}
        if lane_change:
            clearance = np.maximum(0.0, np.abs(dy) - 2.0)
            conflict_values = np.where(
                np.abs(dx) < 8.0,
                np.clip(1.0 - clearance / cfg.conflict_distance, 0.0, 1.0),
                0.0,
            )
            conflict_risk = float(conflict_values.max())
        else:
            conflict_risk = 0.0

        return np.array([ttc_risk, gap_risk, rear_risk, conflict_risk], dtype=np.float32)

    def _weighted(self, components: np.ndarray) -> float:
        weights = np.array(self.config.weights, dtype=np.float32)
        return float(np.clip(np.dot(weights, components), 0.0, 1.0))

    def _density(self, ego: Vehicle, vehicles: list[VehicleSnapshot]) -> float:
        count = 0
        for vehicle in vehicles:
            distance = float(np.linalg.norm(vehicle.position - ego.position))
            if distance <= self.config.density_radius:
                count += 1
        return float(np.clip(count / self.config.density_count, 0.0, 1.0))

    def _ttc_risk_from_component(self, component: float) -> float:
        return float(np.clip(component, 0.0, 1.0))

    def _empty_report(self, legal: list[int]) -> dict[str, Any]:
        return {
            "actions": {},
            "legal": legal,
            "density": 0.0,
            "uncertainty": 0.0,
            "min_ttc_risk": 0.0,
        }

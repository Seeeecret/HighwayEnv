"""Multi-frame kinematic observation with presence masks, TTC and optional noise."""

from __future__ import annotations

from collections import deque

import numpy as np
from gymnasium import spaces

from highway_env.envs.common.observation import ObservationType
from highway_env.vehicle.kinematics import Vehicle

from .utils import local_slot_vehicles


FRAME_SIZE = 36
SLOT_FEATURES = 5
N_SLOTS = 6


def _ttc_risk(dx: float, relative_speed: float, horizon: float) -> float:
    closing = -float(relative_speed)
    if dx <= 0 or closing <= 1e-6:
        return 0.0
    ttc = dx / closing
    return float(np.clip(1.0 - min(ttc, horizon) / horizon, 0.0, 1.0))


def build_frame(env, noise: float = 0.0, rng: np.random.Generator | None = None) -> np.ndarray:
    ego: Vehicle = env.vehicle
    frame = np.zeros(FRAME_SIZE, dtype=np.float32)
    env._obs_noise_cache = {}
    env._obs_accel_cache = {}
    env._obs_cache_valid = True
    if ego is None or ego.lane is None:
        return frame

    horizon = float(env.config.get("risk_horizon", 2.0))
    near_horizon = float(env.config.get("near_horizon", 120.0))
    position_noise = float(env.config.get("position_noise", 100.0))
    speed_noise = float(env.config.get("speed_noise", 20.0))
    policy_dt = 1.0 / float(env.config.get("policy_frequency", 5))
    speed_history = getattr(env, "_obs_speed_history", None)
    if speed_history is None:
        speed_history = env._obs_speed_history = {}
    slots = local_slot_vehicles(ego)
    rng = rng or env.np_random

    frame[0] = np.clip(ego.speed / Vehicle.MAX_SPEED, -1.0, 1.0)
    lanes_count = max(1, int(env.config.get("lanes_count", 4)))
    centre = (lanes_count - 1) / 2.0
    half = max(centre, 1.0)
    frame[1] = np.clip((ego.lane_index[2] - centre) / half, -1.0, 1.0)
    _, ego_lat = ego.lane.local_coordinates(ego.position)
    frame[2] = np.clip(ego_lat / (env.config.get("lane_width", 4.0) / 2.0), -1.0, 1.0)

    ttc_risks = [0.0, 0.0, 0.0]
    for slot_id, entries in enumerate(slots):
        if not entries:
            continue
        vehicle, dx, dy, dv_long, dv_lat = entries[0]
        if noise > 0:
            dx += float(rng.normal(0.0, position_noise * noise))
            dy += float(rng.normal(0.0, 6.0 * noise))
            dv_long += float(rng.normal(0.0, speed_noise * noise))
            dv_lat += float(rng.normal(0.0, speed_noise * noise))
        # The risk predictor consumes these disturbed relative states directly,
        # so it never falls back to the clean simulator state for observed cars.
        env._obs_noise_cache[id(vehicle)] = (dx, dy, dv_long, dv_lat)
        observed_speed = float(ego.speed + dv_long)
        previous = speed_history.get(id(vehicle))
        if previous is not None:
            previous_speed, previous_time = previous
            if abs((float(env.time) - previous_time) - policy_dt) <= 0.5 * policy_dt:
                env._obs_accel_cache[id(vehicle)] = float(
                    np.clip((observed_speed - previous_speed) / policy_dt, -8.0, 6.0)
                )
        speed_history[id(vehicle)] = (observed_speed, float(env.time))
        base = 3 + slot_id * SLOT_FEATURES
        frame[base + 0] = 1.0
        frame[base + 1] = np.clip(dx / near_horizon, -1.0, 1.0)
        frame[base + 2] = np.clip(dy / 12.0, -1.0, 1.0)
        frame[base + 3] = np.clip(dv_long / 20.0, -1.0, 1.0)
        frame[base + 4] = np.clip(dv_lat / 20.0, -1.0, 1.0)
        if slot_id % 2 == 0:
            lane_slot = slot_id // 2
            ttc_risks[lane_slot] = _ttc_risk(dx, dv_long, horizon)

    frame[33:36] = ttc_risks
    return np.clip(frame, -1.0, 1.0).astype(np.float32)


class StackedKinematicObservation(ObservationType):
    """Four-frame stack of a 36-dimensional risk-aware local observation."""

    def __init__(self, env, history_length: int = 4, noise: float = 0.0, **kwargs) -> None:
        super().__init__(env)
        self.history_length = int(history_length)
        self.noise = float(noise)
        self.frames: deque[np.ndarray] | None = None

    def reset(self) -> None:
        self.frames = None

    def space(self) -> spaces.Space:
        return spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.history_length * FRAME_SIZE,),
            dtype=np.float32,
        )

    def set_noise(self, level: float) -> None:
        self.noise = float(max(0.0, level))

    def _current_frame(self) -> np.ndarray:
        rng = getattr(self.env, "_obs_rng", self.env.np_random)
        return build_frame(self.env, noise=self.noise, rng=rng)

    def observe(self) -> np.ndarray:
        frame = self._current_frame()
        if self.frames is None:
            self.frames = deque([frame] * self.history_length, maxlen=self.history_length)
        else:
            self.frames.append(frame)
        return np.concatenate(list(self.frames)).astype(np.float32)

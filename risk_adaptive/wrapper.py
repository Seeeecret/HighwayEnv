"""Risk screening, action masks and the document's TTC/lane-change reward."""

from __future__ import annotations

import math
import time
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from highway_env.vehicle.kinematics import Vehicle

from .config import N_ACTIONS, ProjectConfig
from .risk.filter import ActionFilter
from .risk.predictor import RiskPredictor
from .utils import action_label, current_lane_indices, min_front_ttc


def compute_ttc(env) -> float:
    ego: Vehicle = env.vehicle
    if ego is None:
        return math.inf
    return min_front_ttc(ego, current_lane_indices(ego))


class RiskAdaptiveWrapper(gym.Wrapper):
    """Filter meta-actions by predicted risk and expose the allowed-action mask.

    The returned observation is ``[stacked_features, action_mask]``.  Mask entries
    are 1 for allowed actions.  The reward follows the project specification:
    ``v_norm - 10 * collision - lambda_h * hazard - lambda_l * lane_change``.
    """

    def __init__(self, env, config: ProjectConfig, filter_mode: str | None = None) -> None:
        super().__init__(env)
        self.config = config
        self.predictor = RiskPredictor(config.risk)
        self.filter = ActionFilter(config.filter, config.risk)
        if filter_mode is not None:
            self.filter.filter_config.mode = filter_mode
        self.n_actions = int(getattr(env.action_space, "n", N_ACTIONS))
        base_space = env.observation_space
        self.observation_space = spaces.Box(
            low=-3.0,
            high=3.0,
            shape=(int(np.prod(base_space.shape)) + self.n_actions,),
            dtype=np.float32,
        )
        self._pending_report: dict[str, Any] | None = None
        self._pending_selection: dict[str, Any] | None = None
        self._pending_risk_ms: float = 0.0
        self.episode_metrics = self._empty_episode_metrics()

    def _empty_episode_metrics(self) -> dict[str, float]:
        return {
            "decisions": 0.0,
            "filter_active": 0.0,
            "fallback": 0.0,
            "replaced": 0.0,
            "hazard": 0.0,
            "lane_change": 0.0,
            "min_ttc": math.inf,
            "latency_ms_sum": 0.0,
        }

    def _mask(self, selection: dict[str, Any]) -> np.ndarray:
        mask = np.zeros(self.n_actions, dtype=np.float32)
        for action in selection["allowed"]:
            if 0 <= int(action) < self.n_actions:
                mask[int(action)] = 1.0
        if not mask.any():
            mask[int(np.argmin(mask))] = 1.0
        return mask

    def _compose(self, obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return np.concatenate([np.asarray(obs, dtype=np.float32), mask]).astype(np.float32)

    def _risk_info(
        self,
        report: dict[str, Any],
        selection: dict[str, Any],
        executed: int,
        requested: int,
        actual_ttc: float,
        latency_ms: float,
    ) -> dict[str, Any]:
        actions = report.get("actions", {})
        chosen = actions.get(executed, {})
        return {
            "scores": {str(action): float(entry["risk"]) for action, entry in actions.items()},
            "components": {
                str(action): [float(value) for value in entry["components"]]
                for action, entry in actions.items()
            },
            "threshold": selection["threshold"],
            "density": float(report.get("density", 0.0)),
            "uncertainty": float(report.get("uncertainty", 0.0)),
            "allowed": [int(action) for action in selection["allowed"]],
            "blocked": [int(action) for action in selection["blocked"]],
            "fallback": bool(selection["fallback"]),
            "safe_set_empty": bool(selection["safe_set_empty"]),
            "mode": selection["mode"],
            "executed": int(executed),
            "requested": int(requested),
            "replaced": bool(requested >= 0 and requested not in selection["allowed"]),
            "chosen_risk": float(chosen.get("risk", 0.0)),
            "chosen_components": [float(value) for value in chosen.get("components", [0, 0, 0, 0])],
            "actual_ttc": float(actual_ttc),
            "latency_ms": float(latency_ms),
            "label": action_label(executed) if executed >= 0 else "",
            "trajectory": chosen.get("trajectory"),
        }

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.episode_metrics = self._empty_episode_metrics()
        started = time.perf_counter()
        report = self.predictor.evaluate(
            self.env.unwrapped, noise=self._noise_level()
        )
        selection = self.filter.select(report)
        self._pending_risk_ms = (time.perf_counter() - started) * 1000.0
        self._pending_report = report
        self._pending_selection = selection
        mask = self._mask(selection)
        ttc = compute_ttc(self.env.unwrapped)
        info = dict(info)
        info["risk"] = self._risk_info(report, selection, -1, -1, ttc, self._pending_risk_ms)
        info["action_mask"] = mask.astype(int).tolist()
        info["event"] = getattr(self.env.unwrapped, "event_meta", {})
        return self._compose(obs, mask), info

    def step(self, action):
        start = time.perf_counter()
        env = self.env.unwrapped
        ego = env.vehicle
        report = self._pending_report or self.predictor.evaluate(
            env, noise=self._noise_level()
        )
        selection = self._pending_selection or self.filter.select(report)
        requested = int(action)
        allowed = [int(item) for item in selection["allowed"]]
        if not allowed:
            allowed = list(range(self.n_actions))
        if requested not in allowed:
            scores = selection["scores"]
            executed = min(allowed, key=lambda item: (scores.get(item, 1.0), item))
        else:
            executed = requested
        # Risk computation happens on the previous transition; attribute it to this decision.
        latency_ms = self._pending_risk_ms + (time.perf_counter() - start) * 1000.0

        previous_lane = ego.lane_index[2] if ego.lane is not None else None
        obs, _, terminated, truncated, info = self.env.step(executed)

        crashed = bool(ego.crashed)
        speed = float(ego.speed)
        base_reward = speed / Vehicle.MAX_SPEED - self.config.reward.collision_penalty * float(crashed)
        ttc = compute_ttc(env)
        hazard = float(0.0 < ttc < self.config.reward.ttc_threshold)
        lane_changed = int(ego.lane_index[2] != previous_lane) if previous_lane is not None else 0
        reward = base_reward
        if self.config.reward.use_risk_reward:
            reward -= self.config.reward.lambda_h * hazard
            reward -= self.config.reward.lambda_l * lane_changed

        started = time.perf_counter()
        next_report = self.predictor.evaluate(env, noise=self._noise_level())
        next_selection = self.filter.select(next_report)
        self._pending_risk_ms = (time.perf_counter() - started) * 1000.0
        mask = self._mask(next_selection)
        self._pending_report = next_report
        self._pending_selection = next_selection

        self.episode_metrics["decisions"] += 1.0
        self.episode_metrics["filter_active"] += float(len(selection["blocked"]) > 0)
        self.episode_metrics["fallback"] += float(selection["fallback"])
        self.episode_metrics["replaced"] += float(requested not in allowed)
        self.episode_metrics["hazard"] += hazard
        self.episode_metrics["lane_change"] += lane_changed
        self.episode_metrics["min_ttc"] = min(self.episode_metrics["min_ttc"], ttc)
        self.episode_metrics["latency_ms_sum"] += latency_ms

        info = dict(info)
        info["risk"] = self._risk_info(report, selection, executed, requested, ttc, latency_ms)
        info["action_mask"] = mask.astype(int).tolist()
        info["action_requested"] = requested
        info["action_executed"] = executed
        info["base_reward"] = float(base_reward)
        info["hazard"] = float(hazard)
        info["lane_changed"] = int(lane_changed)
        info["event"] = getattr(env, "event_meta", {})
        info["episode_metrics"] = dict(self.episode_metrics)
        return self._compose(obs, mask), float(reward), terminated, truncated, info

    def set_noise(self, level: float) -> None:
        self.env.unwrapped.set_noise(level)

    def _noise_level(self) -> float:
        return float(getattr(self.env.unwrapped, "_noise", 0.0))

    @property
    def method(self) -> str:
        return self.config.method

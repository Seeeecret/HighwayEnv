"""Gymnasium environment wrapping HighwayEnv with parameterized risk scenarios."""

from __future__ import annotations

from typing import Any

import numpy as np

from highway_env.envs.common.action import action_factory
from highway_env.envs.highway_env import HighwayEnv
from highway_env.road.road import Road, RoadNetwork

from .config import ProjectConfig
from .obs import StackedKinematicObservation
from .scenarios import ScenarioSpec, build_scenario, update_events


class RiskAdaptiveEnv(HighwayEnv):
    """Highway environment with split-aware scenario generation and custom observation."""

    def __init__(
        self,
        project_config: ProjectConfig | None = None,
        render_mode: str | None = None,
        scenario: str = "normal",
        split: str = "train",
        density: str = "mid",
        traffic_behavior: str = "default",
        noise: float = 0.0,
        **env_kwargs: Any,
    ) -> None:
        self.project_config = project_config or ProjectConfig()
        self.scenario_config = self.project_config.scenario
        self.scenario_name = scenario
        self.split = split
        self.density = density
        self.traffic_behavior = traffic_behavior
        self._noise = float(noise)
        self._history_length = int(self.project_config.observation.history_length)
        self.event_meta: dict[str, Any] = {}
        self._obs_noise_cache: dict[int, tuple[float, float, float, float]] = {}
        self._obs_accel_cache: dict[int, float] = {}
        self._obs_speed_history: dict[int, tuple[float, float]] = {}
        self._obs_cache_valid = False
        self._obs_rng = np.random.default_rng(0)

        config = self.project_config.env_config()
        config.update(
            {
                "risk_horizon": self.project_config.risk.horizon,
                "near_horizon": self.project_config.observation.near_horizon,
                "position_noise": self.project_config.observation.position_noise,
                "speed_noise": self.project_config.observation.speed_noise,
                "lane_width": self.scenario_config.lane_width,
            }
        )
        config.update(env_kwargs)
        super().__init__(config=config, render_mode=render_mode)

    def define_spaces(self) -> None:
        self.observation_type = StackedKinematicObservation(
            self,
            history_length=self._history_length,
            noise=self._noise,
        )
        self.action_type = action_factory(self, self.config["action"])
        self.observation_space = self.observation_type.space()
        self.action_space = self.action_type.space()

    def set_scenario(
        self,
        scenario: str,
        split: str | None = None,
        density: str | None = None,
        traffic_behavior: str | None = None,
    ) -> None:
        self.scenario_name = scenario
        if split is not None:
            self.split = split
        if density is not None:
            self.density = density
        if traffic_behavior is not None:
            self.traffic_behavior = traffic_behavior

    def set_noise(self, level: float) -> None:
        self._noise = float(max(0.0, level))
        setter = getattr(self.observation_type, "set_noise", None)
        if setter is not None:
            setter(self._noise)

    def _create_road(self) -> None:
        self.road = Road(
            network=RoadNetwork.straight_road_network(
                self.config["lanes_count"],
                length=float(self.scenario_config.road_length),
                speed_limit=30,
            ),
            np_random=self.np_random,
            record_history=self.config["show_trajectories"],
            neighbour_vehicles_connected_lanes=self.config[
                "neighbour_vehicles_connected_lanes"
            ],
        )

    def _reset(self) -> None:
        self._create_road()
        self._obs_noise_cache = {}
        self._obs_accel_cache = {}
        self._obs_speed_history = {}
        self._obs_cache_valid = False
        # Dedicated stream for sensor noise: keeps traffic randomness independent
        # of how many vehicles happen to be observed at each decision.
        self._obs_rng = np.random.default_rng(int(self.np_random.integers(0, 2**32 - 1)))
        spec = ScenarioSpec(
            name=self.scenario_name,
            split=self.split,
            density=self.density,
            behavior=self.traffic_behavior,
        )
        ego, vehicles, meta = build_scenario(self, spec)
        self.controlled_vehicles = [ego]
        self.road.vehicles = [ego] + vehicles
        self.event_meta = {**meta, "split": self.split, "scenario": spec.name, "density": spec.density}
        self.event_meta["event_vehicles"] = [
            id(vehicle) % 1000 for vehicle in vehicles if hasattr(vehicle, "event_meta")
        ]

    def step(self, action):
        update_events(self, self.time + 1.0 / self.config["policy_frequency"])
        return super().step(action)

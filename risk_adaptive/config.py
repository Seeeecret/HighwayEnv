"""Configuration objects for the risk-adaptive highway driving project."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Any


ACTION_LABELS = {
    0: "LANE_LEFT",
    1: "IDLE",
    2: "LANE_RIGHT",
    3: "FASTER",
    4: "SLOWER",
}
N_ACTIONS = len(ACTION_LABELS)

METHOD_DESCRIPTIONS = {
    "A": "基础 DQN：原始奖励，无风险筛选",
    "B": "DQN + TTC 风险奖励，无风险筛选",
    "C": "DQN + 多因子固定阈值筛选，原始奖励",
    "D": "DQN + TTC 风险奖励 + 多因子动态阈值筛选",
    "D_FIXED": "DQN + TTC 风险奖励 + 多因子固定阈值筛选（受控主消融）",
    "D_DDQN_FIXED": "Double DQN + TTC 风险奖励 + 多因子固定阈值筛选",
    "TTC_FIXED": "风险奖励 + 仅 TTC 因子固定阈值筛选",
    "MULTI_FIXED": "风险奖励 + 多因子固定阈值筛选",
    "MULTI_DYNAMIC": "风险奖励 + 多因子动态阈值筛选",
    "BASE": "与 A 相同的基础 DQN",
}


@dataclass
class ScenarioConfig:
    train_scenarios: tuple[str, ...] = ("normal", "brake", "cutin", "density")
    val_scenarios: tuple[str, ...] = ("normal", "brake", "cutin", "density")
    test_scenarios: tuple[str, ...] = ("normal", "brake", "cutin", "density")
    train_densities: tuple[str, ...] = ("low", "mid", "high")
    val_densities: tuple[str, ...] = ("low", "mid", "high")
    test_densities: tuple[str, ...] = ("low", "mid", "high")
    ego_lane: int = 1
    ego_speed: float = 25.0
    ego_start_s: float = 100.0
    road_length: float = 10000.0
    region_length: float = 700.0
    lane_width: float = 4.0
    train_seed_range: tuple[int, int] = (0, 999)
    val_seed_range: tuple[int, int] = (1000, 1999)
    test_seed_range: tuple[int, int] = (2000, 2999)
    final_test_seed_range: tuple[int, int] = (3000, 3999)
    prediction_seed_range: tuple[int, int] = (4000, 4499)
    densities: dict[str, dict[str, int]] = field(
        default_factory=lambda: {
            "train": {"low": 8, "mid": 18, "high": 35},
            "val": {"low": 8, "mid": 18, "high": 35},
            "test": {"low": 5, "mid": 24, "high": 55},
        }
    )
    brake_ranges: dict[str, dict[str, tuple[float, float]]] = field(
        default_factory=lambda: {
            "train": {
                "gap": (24.0, 40.0),
                "brake": (3.5, 5.0),
                "trigger": (2.0, 4.0),
                "dv": (0.0, 1.5),
            },
            "val": {
                "gap": (20.0, 36.0),
                "brake": (4.0, 5.5),
                "trigger": (2.0, 4.0),
                "dv": (0.0, 1.5),
            },
            "test": {
                "gap": (8.0, 14.0),
                "brake": (6.0, 8.0),
                "trigger": (1.5, 3.0),
                "dv": (0.0, 1.5),
            },
        }
    )
    cutin_ranges: dict[str, dict[str, tuple[float, float]]] = field(
        default_factory=lambda: {
            "train": {
                "gap": (8.0, 16.0),
                "dv": (1.0, 3.0),
                "trigger": (2.0, 4.0),
            },
            "val": {
                "gap": (6.0, 14.0),
                "dv": (2.0, 4.0),
                "trigger": (2.0, 4.0),
            },
            "test": {
                "gap": (3.0, 6.0),
                "dv": (4.0, 6.0),
                "trigger": (1.5, 3.0),
            },
        }
    )


@dataclass
class ObservationConfig:
    history_length: int = 4
    noise: float = 0.0
    position_noise: float = 100.0
    speed_noise: float = 20.0
    near_horizon: float = 120.0
    rear_horizon: float = 60.0


@dataclass
class RewardConfig:
    use_risk_reward: bool = True
    lambda_h: float = 1.0
    lambda_l: float = 0.05
    ttc_threshold: float = 2.0
    collision_penalty: float = 10.0


@dataclass
class RiskConfig:
    horizon: float = 2.0
    dt: float = 0.25
    weights: tuple[float, float, float, float] = (0.4, 0.2, 0.2, 0.2)
    ttc_threshold: float = 2.0
    gap_time: float = 1.5
    gap_distance: float = 10.0
    rear_time: float = 1.0
    rear_distance: float = 6.0
    conflict_distance: float = 10.0
    density_radius: float = 50.0
    density_count: float = 12.0
    uncertainty_scale: float = 0.25
    lane_change_duration: float = 1.5
    fast_acceleration: float = 2.0
    slow_acceleration: float = -3.0

    tau0: float = 0.45
    alpha: float = 0.15
    beta: float = 0.15
    tau_min: float = 0.15
    tau_max: float = 0.80
    ttc_tau0: float = 0.50

    @property
    def steps(self) -> int:
        return max(1, int(round(self.horizon / self.dt)))


@dataclass
class FilterConfig:
    mode: str = "dynamic_multi"
    tie_break: str = "lowest_action_id"


@dataclass
class AgentConfig:
    hidden_sizes: tuple[int, int] = (128, 128)
    gamma: float = 0.99
    learning_rate: float = 5e-4
    batch_size: int = 64
    replay_size: int = 100_000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_fraction: float = 0.30
    target_update_steps: int = 1000
    learning_starts: int = 1000
    train_frequency: int = 1
    double_dqn: bool = True
    gradient_clip: float = 10.0
    device: str = "cpu"


@dataclass
class TrainConfig:
    total_steps: int = 200_000
    seeds: tuple[int, ...] = (0, 1, 2)
    eval_every: int = 25_000
    validation_episodes: int = 10
    log_every: int = 1_000
    output_dir: str = "runs"


@dataclass
class EvalConfig:
    episodes_per_scenario: int = 100
    noise_levels: tuple[float, ...] = (0.0, 0.02, 0.05, 0.10)
    scenarios: tuple[str, ...] = ("normal", "brake", "cutin", "density")
    output_dir: str = "results"


@dataclass
class EnvConfig:
    lanes_count: int = 4
    simulation_frequency: int = 15
    policy_frequency: int = 5
    duration: float = 40.0
    target_speeds: tuple[float, ...] = (20.0, 25.0, 30.0)
    traffic_behavior: str = "default"


@dataclass
class ProjectConfig:
    method: str = "D"
    seed: int = 0
    env: EnvConfig = field(default_factory=EnvConfig)
    scenario: ScenarioConfig = field(default_factory=ScenarioConfig)
    observation: ObservationConfig = field(default_factory=ObservationConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    filter: FilterConfig = field(default_factory=FilterConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def env_config(self) -> dict[str, Any]:
        return {
            "lanes_count": self.env.lanes_count,
            "simulation_frequency": self.env.simulation_frequency,
            "policy_frequency": self.env.policy_frequency,
            "duration": self.env.duration,
            "action": {
                "type": "DiscreteMetaAction",
                "target_speeds": list(self.env.target_speeds),
            },
            "observation": {
                "type": "RiskKinematicObservation",
                "history_length": self.observation.history_length,
                "noise": self.observation.noise,
            },
            "screen_width": 900,
            "screen_height": 200,
            "scaling": 6.0,
            "show_trajectories": True,
        }

    def with_overrides(self, **kwargs: Any) -> ProjectConfig:
        return replace(self, **kwargs)


def method_config(method: str, **overrides: Any) -> ProjectConfig:
    """Build a configuration preset for one experimental group."""
    method = method.upper()
    if method not in METHOD_DESCRIPTIONS:
        raise ValueError(f"Unknown method {method!r}")
    config = ProjectConfig(method=method)
    if method in {"A", "BASE"}:
        config.reward.use_risk_reward = False
        config.filter.mode = "none"
        config.agent.double_dqn = False
    elif method == "B":
        config.reward.use_risk_reward = True
        config.filter.mode = "none"
        config.agent.double_dqn = False
    elif method == "C":
        config.reward.use_risk_reward = False
        config.filter.mode = "fixed_multi"
        config.agent.double_dqn = False
    elif method == "D":
        config.reward.use_risk_reward = True
        config.filter.mode = "dynamic_multi"
        config.agent.double_dqn = False
    elif method == "D_FIXED":
        config.reward.use_risk_reward = True
        config.filter.mode = "fixed_multi"
        config.agent.double_dqn = False
    elif method == "D_DDQN_FIXED":
        config.reward.use_risk_reward = True
        config.filter.mode = "fixed_multi"
        config.agent.double_dqn = True
    elif method == "TTC_FIXED":
        config.reward.use_risk_reward = True
        config.filter.mode = "fixed_ttc"
        config.agent.double_dqn = False
    elif method == "MULTI_FIXED":
        config.reward.use_risk_reward = True
        config.filter.mode = "fixed_multi"
        config.agent.double_dqn = False
    elif method == "MULTI_DYNAMIC":
        config.reward.use_risk_reward = True
        config.filter.mode = "dynamic_multi"
        config.agent.double_dqn = False
    for key, value in overrides.items():
        if not hasattr(config, key):
            raise AttributeError(f"ProjectConfig has no field {key!r}")
        current = getattr(config, key)
        if isinstance(current, (EnvConfig, ScenarioConfig, ObservationConfig,
                                RewardConfig, RiskConfig, FilterConfig,
                                AgentConfig, TrainConfig, EvalConfig)) and isinstance(value, dict):
            for sub_key, sub_value in value.items():
                if not hasattr(current, sub_key):
                    raise AttributeError(f"{type(current).__name__} has no field {sub_key!r}")
                setattr(current, sub_key, sub_value)
        else:
            setattr(config, key, value)
    return config

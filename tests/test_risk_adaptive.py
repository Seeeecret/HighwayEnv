"""Unit and smoke tests for the risk-adaptive extension."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

import risk_adaptive  # noqa: F401  (sets OpenMP environment variables before NumPy/Torch)
from risk_adaptive.agent import DQNAgent
from risk_adaptive.config import AgentConfig, FilterConfig, RiskConfig, method_config
from risk_adaptive.env import RiskAdaptiveEnv
from risk_adaptive.obs import FRAME_SIZE
from risk_adaptive.risk.filter import ActionFilter
from risk_adaptive.scenarios import BrakingIDMVehicle, CutInIDMVehicle
from risk_adaptive.train import train
from risk_adaptive.utils import time_to_collision, wilson_interval
from risk_adaptive.wrapper import RiskAdaptiveWrapper


def make_env(method="D", scenario="brake", split="train", seed=0, noise=0.0, density="mid"):
    config = method_config(method)
    config.observation.noise = noise
    env = RiskAdaptiveEnv(config, scenario=scenario, split=split, density=density, noise=noise)
    return RiskAdaptiveWrapper(env, config), config


def synthetic_report(risks, ttc=None, density=0.5, uncertainty=0.2):
    ttc = ttc or [0.0] * len(risks)
    actions = {
        action: {"risk": float(risk), "components": [float(ttc[action]), 0.0, 0.0, 0.0]}
        for action, risk in enumerate(risks)
    }
    return {
        "legal": list(range(len(risks))),
        "actions": actions,
        "density": density,
        "uncertainty": uncertainty,
    }


def test_config_presets():
    assert method_config("A").filter.mode == "none"
    assert not method_config("A").reward.use_risk_reward
    assert method_config("B").reward.use_risk_reward
    assert method_config("C").filter.mode == "fixed_multi"
    assert not method_config("C").reward.use_risk_reward
    assert method_config("D").filter.mode == "dynamic_multi"
    assert not method_config("D").agent.double_dqn
    assert method_config("TTC_FIXED").filter.mode == "fixed_ttc"


def test_ttc_formula_and_wilson():
    assert time_to_collision(20.0, 25.0, 20.0) == pytest.approx(4.0)
    assert math.isinf(time_to_collision(20.0, 20.0, 25.0))
    assert math.isinf(time_to_collision(-1.0, 25.0, 20.0))
    low, high = wilson_interval(0, 10)
    assert 0.0 <= low < high <= 1.0
    assert high < 0.35


def test_observation_shape_normalization_and_noise():
    env, _ = make_env(noise=0.0)
    obs, info = env.reset(seed=3)
    assert env.observation_space.shape == (4 * FRAME_SIZE + 5,)
    assert obs.shape == (149,)
    assert np.all(obs[:-5] >= -1.0) and np.all(obs[:-5] <= 1.0)
    assert set(np.unique(obs[-5:])) <= {0.0, 1.0}
    assert np.all(obs[-5:] == 1.0)
    assert len(info["risk"]["scores"]) >= 1
    env.close()


def test_stacked_observation_padding_and_history():
    env, _ = make_env(scenario="normal")
    obs, _ = env.reset(seed=4)
    first = obs[:-5].reshape(4, FRAME_SIZE)
    assert np.allclose(first[0], first[1])
    assert np.allclose(first[2], first[3])
    previous = obs[:-5].reshape(4, FRAME_SIZE)[-1]
    obs2, _, _, _, _ = env.step(1)
    latest = obs2[:-5].reshape(4, FRAME_SIZE)[-1]
    assert not np.allclose(previous, latest)
    env.close()


def test_observation_noise_changes_features():
    env_a, _ = make_env(noise=0.0)
    env_b, _ = make_env(noise=0.1)
    obs_a, _ = env_a.reset(seed=8)
    obs_b, _ = env_b.reset(seed=8)
    assert not np.allclose(obs_a[:-5], obs_b[:-5])
    env_a.close()
    env_b.close()


def test_risk_predictor_uses_disturbed_observation():
    env, _ = make_env(noise=0.1)
    env.reset(seed=8)
    unwrapped = env.unwrapped
    cached = set(unwrapped._obs_noise_cache)
    snapshots = env.predictor._snapshots(unwrapped, unwrapped.vehicle, 0.1)
    assert snapshots
    assert {snapshot.key for snapshot in snapshots} <= cached
    truth = {id(vehicle): vehicle.position for vehicle in unwrapped.road.vehicles}
    displacement = np.mean(
        [np.linalg.norm(snapshot.position - truth[snapshot.key]) for snapshot in snapshots]
    )
    assert displacement > 0.5
    env.close()


def test_fixed_and_dynamic_filter():
    risk_config = RiskConfig()
    flt = ActionFilter(FilterConfig(), risk_config)
    report = synthetic_report([0.1, 0.3, 0.6, 0.2, 0.9])
    selection = flt.select(report, "fixed_multi")
    assert selection["allowed"] == [0, 1, 3]
    assert selection["blocked"] == [2, 4]
    assert selection["threshold"] == pytest.approx(risk_config.tau0)

    selection = flt.select(report, "dynamic_multi")
    expected = np.clip(
        risk_config.tau0 - risk_config.alpha * 0.5 - risk_config.beta * 0.2,
        risk_config.tau_min,
        risk_config.tau_max,
    )
    assert selection["threshold"] == pytest.approx(float(expected))

    selection = flt.select(report, "fixed_ttc")
    assert selection["threshold"] == pytest.approx(risk_config.ttc_tau0)
    assert selection["scores"][2] == pytest.approx(0.0)


def test_filter_fallback_uses_min_risk_lowest_id():
    flt = ActionFilter(FilterConfig(), RiskConfig(tau0=0.1))
    report = synthetic_report([0.9, 0.8, 0.8, 1.0, 0.95])
    selection = flt.select(report, "fixed_multi")
    assert selection["fallback"] is True
    assert selection["safe_set_empty"] is True
    assert selection["allowed"] == [1]


def test_filter_none_allows_all():
    flt = ActionFilter(FilterConfig(), RiskConfig())
    selection = flt.select(synthetic_report([0.9, 0.9, 0.9, 0.9, 0.9]), "none")
    assert selection["allowed"] == list(range(5))
    assert selection["blocked"] == []
    assert selection["threshold"] is None


def test_masked_double_dqn_target():
    config = AgentConfig(
        hidden_sizes=(4,),
        gamma=0.9,
        learning_rate=1.0,
        double_dqn=True,
        gradient_clip=0.0,
        batch_size=1,
    )
    agent = DQNAgent(6, config, n_actions=5)
    with torch.no_grad():
        for layer in list(agent.online.net)[:-1]:
            if isinstance(layer, torch.nn.Linear):
                layer.weight.zero_()
                layer.bias.zero_()
        agent.online.net[-1].weight.zero_()
        agent.online.net[-1].bias.copy_(torch.tensor([0.0, 0.0, 5.0, 0.0, 0.0]))
        for layer in list(agent.target.net)[:-1]:
            if isinstance(layer, torch.nn.Linear):
                layer.weight.zero_()
                layer.bias.zero_()
        agent.target.net[-1].weight.zero_()
        agent.target.net[-1].bias.copy_(torch.tensor([10.0, 20.0, 30.0, 40.0, 50.0]))

    next_obs = torch.zeros((1, 6))
    next_obs[0, -5:] = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0])
    batch = {
        "obs": torch.zeros((1, 6)),
        "actions": torch.tensor([0]),
        "rewards": torch.tensor([1.0]),
        "next_obs": next_obs,
        "terminated": torch.tensor([0.0]),
    }
    target = agent._compute_targets(batch)
    assert float(target[0]) == pytest.approx(1.0 + 0.9 * 20.0, abs=1e-3)


def test_masked_dqn_and_termination_targets():
    config = AgentConfig(
        hidden_sizes=(4,),
        gamma=0.9,
        learning_rate=1.0,
        double_dqn=False,
        gradient_clip=0.0,
        batch_size=1,
    )
    for terminated, expected in ((0.0, 1.0 + 0.9 * 10.0), (1.0, 1.0)):
        agent = DQNAgent(6, config, n_actions=5)
        with torch.no_grad():
            for layer in list(agent.online.net)[:-1]:
                if isinstance(layer, torch.nn.Linear):
                    layer.weight.zero_()
                    layer.bias.zero_()
            agent.online.net[-1].weight.zero_()
            agent.online.net[-1].bias.zero_()
            for layer in list(agent.target.net)[:-1]:
                if isinstance(layer, torch.nn.Linear):
                    layer.weight.zero_()
                    layer.bias.zero_()
            agent.target.net[-1].weight.zero_()
            agent.target.net[-1].bias.copy_(torch.tensor([10.0, 20.0, 30.0, 40.0, 50.0]))
        next_obs = torch.zeros((1, 6))
        next_obs[0, -5:] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0])
        batch = {
            "obs": torch.zeros((1, 6)),
            "actions": torch.tensor([0]),
            "rewards": torch.tensor([1.0]),
            "next_obs": next_obs,
            "terminated": torch.tensor([terminated]),
        }
        target = agent._compute_targets(batch)
        assert float(target[0]) == pytest.approx(expected, abs=1e-3)


def test_scenario_split_ranges_and_events():
    env, _ = make_env(scenario="brake", split="train", density="mid")
    env.reset(seed=11)
    braking = [v for v in env.unwrapped.road.vehicles if isinstance(v, BrakingIDMVehicle)]
    assert braking
    trigger = braking[0].brake_at
    assert 2.0 <= trigger <= 4.0
    env.close()

    env, _ = make_env(scenario="brake", split="test", density="mid")
    env.reset(seed=2001)
    braking = [v for v in env.unwrapped.road.vehicles if isinstance(v, BrakingIDMVehicle)]
    assert braking
    assert 1.5 <= braking[0].brake_at <= 3.0
    env.close()


def test_cut_in_trigger():
    env, _ = make_env(scenario="cutin", split="train", density="mid")
    env.reset(seed=12)
    cut_in = [v for v in env.unwrapped.road.vehicles if isinstance(v, CutInIDMVehicle)]
    assert cut_in
    vehicle = cut_in[0]
    ego_lane = env.unwrapped.vehicle.lane_index[2]
    for _ in range(30):
        env.step(1)
        if vehicle.event_active:
            break
    assert vehicle.event_active
    assert vehicle.target_lane_index[2] == ego_lane
    env.close()


def test_reward_composition_and_mask():
    env, config = make_env(scenario="brake", split="train", density="low")
    obs, _ = env.reset(seed=13)
    for _ in range(5):
        obs, reward, terminated, truncated, info = env.step(1)
        assert reward == pytest.approx(
            info["base_reward"]
            - config.reward.lambda_h * info["hazard"]
            - config.reward.lambda_l * info["lane_changed"],
            abs=1e-6,
        )
        assert env.action_space.contains(int(info["action_executed"]))
        if terminated or truncated:
            break
    env.close()


def test_training_smoke(tmp_path):
    config = method_config("D")
    config.train.validation_episodes = 0
    result = train(
        "D",
        0,
        config=config,
        output_dir=tmp_path,
        total_steps=30,
        validate=False,
        verbose=False,
    )
    assert result["steps"] == 30
    assert (tmp_path / "D" / "seed_0" / "last.pt").exists()
    assert (tmp_path / "D" / "seed_0" / "train_log.csv").exists()

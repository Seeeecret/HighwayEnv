"""Policy evaluation on held-out seeds, scenarios and noise levels."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from .agent import DQNAgent
from .config import ProjectConfig, method_config
from .env import RiskAdaptiveEnv
from .metrics import save_episodes_csv, summarize_by_scenario, summarize_episodes
from .utils import write_json
from .wrapper import RiskAdaptiveWrapper


def _density_schedule(episodes: int, densities: tuple[str, ...]) -> list[str]:
    schedule = [densities[index % len(densities)] for index in range(episodes)]
    return schedule


def run_episode(
    env: RiskAdaptiveWrapper,
    agent: DQNAgent,
    seed: int,
    scenario: str,
    density: str,
    noise: float = 0.0,
    behavior: str = "default",
    keep_records: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    env.unwrapped.set_scenario(scenario, density=density, traffic_behavior=behavior)
    env.unwrapped.set_noise(noise)
    obs, info = env.reset(seed=seed)
    n_actions = int(env.action_space.n)
    ttc_series: list[float] = []
    predicted_series: list[float] = []
    speeds: list[float] = []
    returns: list[float] = []
    base_returns: list[float] = []
    lane_changes = 0.0
    screening = 0.0
    interventions = 0.0
    fallbacks = 0.0
    replacements = 0.0
    blocked_counts = np.zeros(n_actions, dtype=float)
    agent_latency_sum = 0.0
    risk_latency_sum = 0.0
    distance = 0.0
    policy_dt = 1.0 / float(env.unwrapped.config["policy_frequency"])
    decisions = 0
    collision = 0
    records: list[dict[str, Any]] = []
    crashed = False

    while True:
        mask = obs[-n_actions:]
        allowed = np.flatnonzero(mask > 0.5)
        if allowed.size == 0:
            allowed = np.arange(n_actions)
        start = time.perf_counter()
        q_values = agent.q_values(obs)
        action = int(allowed[int(np.argmax(q_values[allowed]))])
        agent_latency = (time.perf_counter() - start) * 1000.0
        next_obs, reward, terminated, truncated, info = env.step(action)
        decisions += 1
        risk = info["risk"]
        blocked = [int(item) for item in risk["blocked"]]
        if blocked and risk["mode"] != "none":
            screening += 1.0
            for blocked_action in blocked:
                blocked_counts[blocked_action] += 1.0
            legal = sorted(set(int(item) for item in risk["allowed"]) | set(blocked))
            proposed = int(legal[int(np.argmax(q_values[legal]))])
            interventions += float(proposed in blocked)
        ttc_series.append(float(risk["actual_ttc"]))
        predicted_series.append(float(risk["chosen_components"][0]))
        speeds.append(float(env.unwrapped.vehicle.speed))
        distance += float(env.unwrapped.vehicle.speed) * policy_dt
        returns.append(float(reward))
        base_returns.append(float(info.get("base_reward", reward)))
        lane_changes += float(info.get("lane_changed", 0))
        fallbacks += float(risk["fallback"])
        replacements += float(risk["replaced"])
        agent_latency_sum += agent_latency
        risk_latency_sum += float(risk["latency_ms"])
        if keep_records:
            records.append(
                {
                    "decision": decisions,
                    "time": float(env.unwrapped.time),
                    "action": int(action),
                    "executed": int(risk["executed"]),
                    "reward": float(reward),
                    "q_values": q_values.astype(float).tolist(),
                    "risk": {
                        "scores": dict(risk["scores"]),
                        "components": dict(risk["components"]),
                        "threshold": risk["threshold"],
                        "allowed": list(risk["allowed"]),
                        "blocked": list(risk["blocked"]),
                        "fallback": risk["fallback"],
                        "density": risk["density"],
                        "uncertainty": risk["uncertainty"],
                        "chosen_risk": risk["chosen_risk"],
                        "actual_ttc": risk["actual_ttc"],
                        "trajectory": np.asarray(risk["trajectory"]).tolist() if risk["trajectory"] is not None else None,
                    },
                    "speed": float(env.unwrapped.vehicle.speed),
                    "position": np.asarray(env.unwrapped.vehicle.position).tolist(),
                    "lane": int(env.unwrapped.vehicle.lane_index[2]),
                }
            )
        crashed = crashed or bool(env.unwrapped.vehicle.crashed)
        if terminated or truncated:
            collision = int(crashed)
            break
        obs = next_obs

    future_steps = max(1, int(round(2.0 * env.unwrapped.config["policy_frequency"])))
    tp = fp = fn = tn = 0
    for index, predicted in enumerate(predicted_series):
        future = ttc_series[index : index + future_steps]
        actual = bool(future and min(future) < 2.0)
        warning = bool(predicted > 1e-9)
        if warning and actual:
            tp += 1
        elif warning and not actual:
            fp += 1
        elif not warning and actual:
            fn += 1
        else:
            tn += 1

    min_ttc = float(min(ttc_series)) if ttc_series else math.inf
    episode = {
        "scenario": scenario,
        "density": density,
        "seed": int(seed),
        "split": env.unwrapped.split,
        "behavior": behavior,
        "noise": float(noise),
        "method": env.method,
        "collision": collision,
        "dangerous": int(min_ttc < 2.0),
        "min_ttc": min_ttc,
        "avg_speed": float(np.mean(speeds)) if speeds else 0.0,
        "distance": distance,
        "return": float(np.sum(returns)) if returns else 0.0,
        "base_return": float(np.sum(base_returns)) if base_returns else 0.0,
        "decisions": decisions,
        "lane_changes": lane_changes,
        "screening": screening,
        "interventions": interventions,
        "blocked_counts": blocked_counts.tolist(),
        "fallback": fallbacks,
        "replaced": replacements,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "agent_latency_sum_ms": agent_latency_sum,
        "risk_latency_sum_ms": risk_latency_sum,
        "latency_sum_ms": agent_latency_sum + risk_latency_sum,
        "event_type": info.get("event", {}).get("type", scenario),
        "event_trigger": info.get("event", {}).get("trigger"),
    }
    return episode, records


def evaluate_agent(
    agent: DQNAgent,
    config: ProjectConfig,
    split: str = "test",
    episodes: int = 100,
    scenarios: tuple[str, ...] | None = None,
    densities: tuple[str, ...] | None = None,
    noise: float = 0.0,
    behavior: str = "default",
    filter_mode: str | None = None,
    keep_records: bool = False,
    render_mode: str | None = None,
    seed_offset: int = 0,
) -> dict[str, Any]:
    config = copy.deepcopy(config)
    scenarios = tuple(scenarios or config.scenario.test_scenarios)
    densities = tuple(densities or config.scenario.test_densities)
    env = RiskAdaptiveEnv(
        project_config=config,
        render_mode=render_mode,
        scenario=scenarios[0],
        split=split,
        density=densities[0],
        traffic_behavior=behavior,
        noise=noise,
    )
    env = RiskAdaptiveWrapper(env, config, filter_mode=filter_mode)
    seed_bounds = {
        "train": config.scenario.train_seed_range,
        "val": config.scenario.val_seed_range,
        "test": config.scenario.test_seed_range,
        "final": config.scenario.final_test_seed_range,
        "prediction": config.scenario.prediction_seed_range,
    }.get(split, config.scenario.test_seed_range)
    seed_counter = 0
    all_episodes: list[dict[str, Any]] = []
    all_records: list[dict[str, Any]] = []
    span = seed_bounds[1] - seed_bounds[0] + 1
    started = time.perf_counter()
    try:
        for scenario in scenarios:
            scenario_densities = ("high",) if scenario == "density" else densities
            for density in _density_schedule(episodes, scenario_densities):
                seed = seed_bounds[0] + (seed_offset + seed_counter) % span
                seed_counter += 1
                episode, records = run_episode(
                    env,
                    agent,
                    seed,
                    scenario,
                    density,
                    noise=noise,
                    behavior=behavior,
                    keep_records=keep_records,
                )
                all_episodes.append(episode)
                if keep_records:
                    for record in records:
                        record["scenario"] = scenario
                        record["seed"] = seed
                    all_records.extend(records)
    finally:
        env.close()

    summary = summarize_episodes(all_episodes)
    by_scenario = summarize_by_scenario(all_episodes)
    result = {
        "method": config.method,
        "split": split,
        "noise": float(noise),
        "behavior": behavior,
        "filter_mode": filter_mode or config.filter.mode,
        "summary": summary,
        "by_scenario": by_scenario,
        "episodes": all_episodes,
        "wall_time_s": time.perf_counter() - started,
    }
    if keep_records:
        result["records"] = all_records
    return result


def load_agent(path: str | Path, config: ProjectConfig, seed: int = 0) -> DQNAgent:
    return DQNAgent.load(path, config.agent, seed=seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained policy on held-out test seeds.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--method", default="D")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--scenarios", default=None, help="Comma-separated scenario names")
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--behavior", default="default", choices=["default", "aggressive", "conservative"])
    parser.add_argument("--filter-mode", default=None, choices=["none", "fixed_ttc", "fixed_multi", "dynamic_multi"])
    parser.add_argument("--out", default="results/eval")
    args = parser.parse_args()

    config = method_config(args.method)
    config.observation.noise = args.noise
    agent = load_agent(args.model, config, seed=0)
    scenarios = (
        tuple(part.strip() for part in args.scenarios.split(","))
        if args.scenarios
        else config.scenario.test_scenarios
    )
    episodes = args.episodes or config.evaluation.episodes_per_scenario
    result = evaluate_agent(
        agent,
        config,
        split=args.split,
        episodes=episodes,
        scenarios=scenarios,
        noise=args.noise,
        behavior=args.behavior,
        filter_mode=args.filter_mode,
    )
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    save_episodes_csv(output / "episodes.csv", result["episodes"])
    write_json(output / "summary.json", {key: value for key, value in result.items() if key != "episodes"})
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    print(json.dumps({name: summary["collision_rate"] for name, summary in result["by_scenario"].items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

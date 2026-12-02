"""Masked DQN / Double DQN training with validation and checkpointing."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .agent import DQNAgent
from .config import ProjectConfig, method_config
from .env import RiskAdaptiveEnv
from .evaluate import evaluate_agent
from .replay import ReplayBuffer
from .utils import seed_in_range, write_json
from .wrapper import RiskAdaptiveWrapper


def _make_env(config: ProjectConfig) -> RiskAdaptiveWrapper:
    env = RiskAdaptiveEnv(
        project_config=config,
        scenario=config.scenario.train_scenarios[0],
        split="train",
        density="mid",
    )
    return RiskAdaptiveWrapper(env, config)


def _sample_scenario(
    config: ProjectConfig, rng: np.random.Generator
) -> tuple[str, str]:
    scenario = str(rng.choice(config.scenario.train_scenarios))
    density = str(rng.choice(config.scenario.train_densities))
    if scenario == "density":
        density = "high"
    return scenario, density


def train(
    method: str,
    seed: int,
    config: ProjectConfig | None = None,
    output_dir: str | Path | None = None,
    total_steps: int | None = None,
    validate: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    config = config or method_config(method)
    total_steps = int(total_steps or config.train.total_steps)
    config.train.total_steps = total_steps
    config.seed = int(seed)
    output = Path(output_dir or config.train.output_dir) / method / f"seed_{seed}"
    output.mkdir(parents=True, exist_ok=True)
    (output / "episodes.jsonl").write_text("", encoding="utf-8")

    env = _make_env(config)
    n_actions = int(env.action_space.n)
    obs_dim = int(np.prod(env.observation_space.shape))
    agent = DQNAgent(obs_dim, config.agent, n_actions=n_actions, seed=seed)
    buffer = ReplayBuffer(config.agent.replay_size, obs_dim, seed=seed + 1)

    scenario_rng = np.random.default_rng(seed + 7777)
    episode_seed_rng = np.random.default_rng(seed + 8888)
    scenario, density = _sample_scenario(config, scenario_rng)
    env.unwrapped.set_scenario(scenario, split="train", density=density)
    episode_seed = seed_in_range(episode_seed_rng, config.scenario.train_seed_range)
    obs, info = env.reset(seed=episode_seed)

    episode_index = 1
    episode_return = 0.0
    episode_speeds: list[float] = []
    episode_lane_changes = 0.0
    episode_risks: list[float] = []
    episode_filter_active = 0.0
    episode_fallback = 0.0
    episode_hazard = 0.0
    episode_collision = 0
    episode_start = time.perf_counter()

    train_log = output / "train_log.csv"
    with train_log.open("w", newline="", encoding="utf-8") as log_handle:
        writer = csv.DictWriter(
            log_handle,
            fieldnames=[
                "step",
                "episode",
                "scenario",
                "density",
                "epsilon",
                "loss",
                "reward",
                "return",
                "speed",
                "risk",
                "hazard",
                "filter_active",
                "fallback",
                "scenario_trigger",
            ],
        )
        writer.writeheader()
        best_score = (2.0, -1e9)
        last_validation: dict[str, Any] | None = None
        started = time.perf_counter()
        loss = 0.0
        for step in range(1, total_steps + 1):
            mask = obs[-n_actions:]
            epsilon = agent.epsilon_for(step, total_steps)
            action = agent.act(obs, mask, epsilon)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            buffer.add(obs, action, reward, next_obs, terminated, truncated)

            episode_return += float(reward)
            episode_speeds.append(float(env.unwrapped.vehicle.speed))
            episode_lane_changes += float(info.get("lane_changed", 0))
            episode_risks.append(float(info["risk"]["chosen_risk"]))
            episode_filter_active += float(len(info["risk"]["blocked"]) > 0)
            episode_fallback += float(info["risk"]["fallback"])
            episode_hazard += float(info.get("hazard", 0.0))
            episode_collision = max(episode_collision, int(env.unwrapped.vehicle.crashed))

            if len(buffer) >= max(config.agent.learning_starts, config.agent.batch_size) and step % config.agent.train_frequency == 0:
                loss = agent.update(buffer.sample(config.agent.batch_size))
            if step % config.agent.target_update_steps == 0:
                agent.sync_target()

            if step % config.train.log_every == 0:
                writer.writerow(
                    {
                        "step": step,
                        "episode": episode_index,
                        "scenario": scenario,
                        "density": density,
                        "epsilon": round(epsilon, 6),
                        "loss": round(float(loss), 6),
                        "reward": round(float(reward), 6),
                        "return": round(episode_return, 4),
                        "speed": round(float(env.unwrapped.vehicle.speed), 3),
                        "risk": round(float(info["risk"]["chosen_risk"]), 4),
                        "hazard": int(info.get("hazard", 0)),
                        "filter_active": int(len(info["risk"]["blocked"]) > 0),
                        "fallback": int(info["risk"]["fallback"]),
                        "scenario_trigger": info.get("event", {}).get("trigger"),
                    }
                )
                log_handle.flush()

            if verbose and step % 5000 == 0:
                elapsed = time.perf_counter() - started
                print(
                    f"[{method} seed {seed}] step {step}/{total_steps} "
                    f"eps {epsilon:.3f} loss {loss:.4f} return {episode_return:.2f} "
                    f"elapsed {elapsed/60:.1f} min",
                    flush=True,
                )

            if done:
                episode_metrics = {
                    "method": method,
                    "seed": seed,
                    "episode": episode_index,
                    "scenario": scenario,
                    "density": density,
                    "duration_s": time.perf_counter() - episode_start,
                    "return": episode_return,
                    "length": len(episode_speeds),
                    "avg_speed": float(np.mean(episode_speeds)) if episode_speeds else 0.0,
                    "collision": episode_collision,
                    "lane_changes": episode_lane_changes,
                    "mean_risk": float(np.mean(episode_risks)) if episode_risks else 0.0,
                    "intervention_rate": episode_filter_active / max(1, len(episode_risks)),
                    "fallback_rate": episode_fallback / max(1, len(episode_risks)),
                    "hazard_rate": episode_hazard / max(1, len(episode_risks)),
                    "episode_seed": episode_seed,
                }
                with (output / "episodes.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(episode_metrics, ensure_ascii=False) + "\n")

                episode_index += 1
                episode_return = 0.0
                episode_speeds = []
                episode_lane_changes = 0.0
                episode_risks = []
                episode_filter_active = 0.0
                episode_fallback = 0.0
                episode_hazard = 0.0
                episode_collision = 0
                episode_start = time.perf_counter()
                scenario, density = _sample_scenario(config, scenario_rng)
                env.unwrapped.set_scenario(scenario, split="train", density=density)
                episode_seed = seed_in_range(episode_seed_rng, config.scenario.train_seed_range)
                obs, info = env.reset(seed=episode_seed)
            else:
                obs = next_obs

            if (
                validate
                and config.train.validation_episodes > 0
                and step % config.train.eval_every == 0
                and step < total_steps
            ):
                validation = evaluate_agent(
                    agent,
                    config,
                    split="val",
                    episodes=config.train.validation_episodes,
                    scenarios=config.scenario.val_scenarios,
                    densities=config.scenario.val_densities,
                    noise=0.0,
                )
                last_validation = validation
                summary = validation["summary"]
                score = (float(summary["collision_rate"]), -float(summary["avg_return"]))
                if score < best_score:
                    best_score = score
                    agent.save(
                        output / "best.pt",
                        extra={
                            "step": step,
                            "seed": seed,
                            "method": method,
                            "validation": summary,
                        },
                    )
                write_json(output / "validation.json", {"step": step, "summary": summary})
                if verbose:
                    print(
                        f"[{method} seed {seed}] val step {step}: "
                        f"collision {summary['collision_rate']:.3f} "
                        f"speed {summary['avg_speed']:.2f}",
                        flush=True,
                    )

    env.close()
    agent.save(output / "last.pt", extra={"step": total_steps, "seed": seed, "method": method})
    if not (output / "best.pt").exists():
        agent.save(output / "best.pt", extra={"step": total_steps, "seed": seed, "method": method})

    training_time = time.perf_counter() - started
    write_json(output / "config.json", config.to_dict())
    write_json(
        output / "training_summary.json",
        {
            "method": method,
            "seed": seed,
            "steps": total_steps,
            "training_time_s": training_time,
            "episodes": episode_index - 1,
            "best_validation": last_validation["summary"] if last_validation else None,
            "final_loss": float(loss),
            "updates": agent.updates,
            "best_score": list(best_score),
        },
    )
    return {
        "method": method,
        "seed": seed,
        "output_dir": str(output),
        "training_time_s": training_time,
        "steps": total_steps,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a masked DQN/Double DQN risk-adaptive policy.")
    parser.add_argument(
        "--method",
        default="D",
        choices=[
            "A",
            "B",
            "C",
            "D",
            "BASE",
            "TTC_FIXED",
            "MULTI_FIXED",
            "MULTI_DYNAMIC",
            "D_FIXED",
            "D_DDQN_FIXED",
        ],
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--no-validation", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = method_config(args.method)
    steps = args.steps
    if args.smoke:
        steps = steps or 2000
        config.train.validation_episodes = 2
        config.train.eval_every = 1000
    result = train(
        args.method,
        args.seed,
        config=config,
        output_dir=args.output,
        total_steps=steps,
        validate=not args.no_validation,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

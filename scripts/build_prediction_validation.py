"""Build an independent candidate-action conflict validation set.

For every decision state in held-out prediction episodes (seed block 4000-4499),
all road-legal candidate actions are labelled by a 2 s counterfactual rollout:

* clone the environment,
* execute the candidate meta-action once, then keep IDLE (the target lane and
  target speed set by the action persist),
* mark a conflict if the branch crashes, develops a same-lane/target-lane TTC
  below 2 s, or passes within 5 m of another vehicle with lateral overlap.

Lane-change candidates additionally receive target-lane front and rear labels:
front conflict if the gap is below 10 m or TTC below 2 s; rear conflict if the
gap is below 6 m or rear TTC below 1 s (matching the predictor's thresholds).

The predicted score is the analytic risk predictor's output computed from the
same observation the policy sees.  No final-test seed is touched here.
"""
from __future__ import annotations

import argparse
import copy
import csv
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

PROJECT = Path(r"C:\Users\白浩然\Desktop\强化学习\期末项目")
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import numpy as np

from risk_adaptive.agent import DQNAgent
from risk_adaptive.config import ACTION_LABELS, method_config
from risk_adaptive.env import RiskAdaptiveEnv
from risk_adaptive.utils import current_lane_indices, min_front_ttc
from risk_adaptive.wrapper import RiskAdaptiveWrapper

RUNS_DIR = PROJECT / "runs_controlled"
OUT_DIR = PROJECT / "results_prediction"
MODEL_METHOD = "B"
PREDICTION_START = 4000
SCENARIOS = ("normal", "brake", "cutin", "density")
FIELDS = [
    "model_seed",
    "scenario",
    "density",
    "episode_seed",
    "episode_id",
    "decision",
    "time",
    "action",
    "action_label",
    "chosen_action",
    "legal_actions",
    "risk",
    "risk_ttc",
    "risk_gap",
    "risk_rear",
    "risk_conflict",
    "risk_ca",
    "density_feature",
    "uncertainty",
    "label",
    "lane_change",
    "target_lane",
    "target_front_label",
    "target_rear_label",
    "branch_crash",
    "branch_min_ttc",
    "branch_min_near_gap",
    "target_front_min_gap",
    "target_front_min_ttc",
    "target_rear_min_gap",
    "target_rear_min_ttc",
]


def _near_gap(ego) -> float:
    """Minimum longitudinal separation to a vehicle with lateral overlap."""
    if ego.lane is None:
        return math.inf
    ego_s, ego_lat = ego.lane.local_coordinates(ego.position)
    best = math.inf
    for other in ego.road.vehicles:
        if other is ego:
            continue
        s, lat = ego.lane.local_coordinates(other.position)
        if abs(lat - ego_lat) < 2.0:
            best = min(best, abs(s - ego_s))
    return float(best)


def _target_gap_ttc(ego, target_lane) -> tuple[float, float, float, float]:
    """Return (front gap, front TTC, rear gap, rear TTC) on a target lane."""
    lane = ego.road.network.get_lane(target_lane)
    front, rear = ego.road.neighbour_vehicles(ego, target_lane)
    front_gap = front_ttc = rear_gap = rear_ttc = math.inf
    if front is not None:
        front_gap = float(ego.lane_distance_to(front, lane))
        closing = float(ego.speed) - float(front.speed)
        if front_gap > 0 and closing > 1e-3:
            front_ttc = front_gap / closing
    if rear is not None:
        rear_gap = float(-ego.lane_distance_to(rear, lane))
        closing = float(rear.speed) - float(ego.speed)
        if rear_gap > 0 and closing > 1e-3:
            rear_ttc = rear_gap / closing
    return front_gap, front_ttc, rear_gap, rear_ttc


def counterfactual_label(env, action: int) -> dict[str, Any]:
    """Roll a cloned environment for 2 s with one candidate meta-action."""
    clone = copy.deepcopy(env)
    ego = clone.vehicle
    original_lane = ego.lane_index
    crashed = False
    min_ttc = math.inf
    min_near = math.inf
    target_lane = None
    front_gap = front_ttc = rear_gap = rear_ttc = math.inf

    # Apply the candidate once; the resulting target lane/speed persists through
    # the IDLE steps, matching a "take this action now and hold it" probe.
    try:
        clone.step(int(action))
    except Exception:
        return {
            "label": True,
            "crash": True,
            "min_ttc": 0.0,
            "min_near_gap": 0.0,
            "lane_change": False,
            "target_lane": None,
            "target_front": True,
            "target_rear": True,
            "target_front_min_gap": 0.0,
            "target_front_min_ttc": 0.0,
            "target_rear_min_gap": 0.0,
            "target_rear_min_ttc": 0.0,
        }
    ego = clone.vehicle
    lane_change = int(action) in (0, 2) and ego.target_lane_index != original_lane
    if lane_change:
        target_lane = ego.target_lane_index

    for step in range(10):
        if step > 0:
            try:
                clone.step(1)
            except Exception:
                crashed = True
                break
        ego = clone.vehicle
        crashed = crashed or bool(ego.crashed)
        min_ttc = min(min_ttc, min_front_ttc(ego, current_lane_indices(ego)))
        min_near = min(min_near, _near_gap(ego))
        if target_lane is not None:
            fg, ft, rg, rt = _target_gap_ttc(ego, target_lane)
            front_gap = min(front_gap, fg)
            front_ttc = min(front_ttc, ft)
            rear_gap = min(rear_gap, rg)
            rear_ttc = min(rear_ttc, rt)
        if crashed:
            break
    clone.close()

    target_front = bool(
        lane_change
        and (crashed or front_gap < 10.0 or front_ttc < 2.0)
    )
    target_rear = bool(
        lane_change
        and (crashed or rear_gap < 6.0 or rear_ttc < 1.0)
    )
    label = bool(crashed or min_ttc < 2.0 or min_near < 5.0)
    return {
        "label": label,
        "crash": bool(crashed),
        "min_ttc": float(min_ttc),
        "min_near_gap": float(min_near),
        "lane_change": bool(lane_change),
        "target_lane": None if target_lane is None else int(target_lane[2]),
        "target_front": target_front,
        "target_rear": target_rear,
        "target_front_min_gap": float(front_gap),
        "target_front_min_ttc": float(front_ttc),
        "target_rear_min_gap": float(rear_gap),
        "target_rear_min_ttc": float(rear_ttc),
    }


def collect_job(args: tuple[int, str, int, str]) -> dict[str, Any]:
    model_seed, scenario, episodes, job_name = args
    config = method_config(MODEL_METHOD)
    config.observation.noise = 0.0
    model_path = RUNS_DIR / MODEL_METHOD / f"seed_{model_seed}" / "last.pt"
    agent = DQNAgent.load(model_path, config.agent, seed=model_seed)
    env = RiskAdaptiveWrapper(
        RiskAdaptiveEnv(
            project_config=config,
            scenario=scenario,
            split="prediction",
            density="mid",
        ),
        config,
        filter_mode="none",
    )
    rows: list[dict[str, Any]] = []
    densities = ("high",) if scenario == "density" else ("low", "mid", "high")
    episode_count = 0
    started = time.perf_counter()
    try:
        for episode_index in range(episodes):
            density = densities[episode_index % len(densities)]
            episode_seed = PREDICTION_START + episode_index
            episode_id = f"m{model_seed}_{scenario}_{episode_seed}"
            env.unwrapped.set_scenario(scenario, density=density)
            obs, _ = env.reset(seed=episode_seed)
            decision = 0
            while True:
                report = env._pending_report
                legal = sorted(int(action) for action in report.get("legal", []))
                if not legal:
                    break
                q_values = agent.q_values(obs)
                chosen = max(legal, key=lambda action: float(q_values[action]))
                for action in legal:
                    entry = report["actions"].get(action)
                    if entry is None:
                        continue
                    outcome = counterfactual_label(env.unwrapped, action)
                    components = [float(value) for value in entry["components"]]
                    rows.append(
                        {
                            "model_seed": int(model_seed),
                            "scenario": scenario,
                            "density": density,
                            "episode_seed": int(episode_seed),
                            "episode_id": episode_id,
                            "decision": int(decision),
                            "time": round(float(env.unwrapped.time), 3),
                            "action": int(action),
                            "action_label": ACTION_LABELS.get(int(action), str(action)),
                            "chosen_action": int(chosen),
                            "legal_actions": "|".join(str(item) for item in legal),
                            "risk": round(float(entry["risk"]), 6),
                            "risk_ttc": round(components[0], 6),
                            "risk_gap": round(components[1], 6),
                            "risk_rear": round(components[2], 6),
                            "risk_conflict": round(components[3], 6),
                            "risk_ca": round(float(entry.get("risk_ca", 0.0)), 6),
                            "density_feature": round(float(report.get("density", 0.0)), 6),
                            "uncertainty": round(float(report.get("uncertainty", 0.0)), 6),
                            "label": int(bool(outcome["label"])),
                            "lane_change": int(bool(outcome["lane_change"])),
                            "target_lane": "" if outcome["target_lane"] is None else outcome["target_lane"],
                            "target_front_label": int(bool(outcome["target_front"])) if outcome["lane_change"] else -1,
                            "target_rear_label": int(bool(outcome["target_rear"])) if outcome["lane_change"] else -1,
                            "branch_crash": int(bool(outcome["crash"])),
                            "branch_min_ttc": round(float(outcome["min_ttc"]), 4),
                            "branch_min_near_gap": round(float(outcome["min_near_gap"]), 4),
                            "target_front_min_gap": round(float(outcome["target_front_min_gap"]), 4),
                            "target_front_min_ttc": round(float(outcome["target_front_min_ttc"]), 4),
                            "target_rear_min_gap": round(float(outcome["target_rear_min_gap"]), 4),
                            "target_rear_min_ttc": round(float(outcome["target_rear_min_ttc"]), 4),
                        }
                    )
                obs, _, terminated, truncated, _ = env.step(chosen)
                decision += 1
                if terminated or truncated:
                    break
            episode_count += 1
            if episode_count % 2 == 0:
                print(
                    f"[{job_name}] {episode_count}/{episodes} episodes, "
                    f"{len(rows)} rows, {time.perf_counter()-started:.0f}s",
                    flush=True,
                )
    finally:
        env.close()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    partial = OUT_DIR / "raw" / f"{job_name}.csv"
    partial.parent.mkdir(parents=True, exist_ok=True)
    with partial.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return {
        "job": job_name,
        "rows": len(rows),
        "episodes": episode_count,
        "wall_time_s": round(time.perf_counter() - started, 1),
        "path": str(partial),
    }


def merge(output: Path) -> int:
    files = sorted((OUT_DIR / "raw").glob("*.csv"))
    total = 0
    with output.open("w", newline="", encoding="utf-8") as dest:
        writer = csv.DictWriter(dest, fieldnames=FIELDS)
        writer.writeheader()
        for path in files:
            with path.open("r", newline="", encoding="utf-8") as source:
                reader = csv.DictReader(source)
                for row in reader:
                    writer.writerow(row)
                    total += 1
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description="Candidate-action prediction validation set.")
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--scenarios", default=",".join(SCENARIOS))
    parser.add_argument("--out", default=str(OUT_DIR / "candidate_labels.csv"))
    args = parser.parse_args()
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    scenarios = [item.strip() for item in args.scenarios.split(",") if item.strip()]
    jobs = [
        (seed, scenario, args.episodes, f"m{seed}_{scenario}")
        for seed in seeds
        for scenario in scenarios
    ]
    print(f"submitting {len(jobs)} jobs", flush=True)
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
        futures = {pool.submit(collect_job, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:  # noqa: BLE001
                print(f"[failed] {job}: {exc!r}", flush=True)
                raise
    total = merge(Path(args.out))
    print(f"wrote {total} rows to {args.out}", flush=True)
    print(f"job wall times: {[item['wall_time_s'] for item in results]}", flush=True)


if __name__ == "__main__":
    main()

"""Post-hoc IDM and gap-rule baseline on the original 200 test scenarios.

Run with the extracted audit source on PYTHONPATH and the audit dependencies.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from risk_adaptive.config import method_config
from risk_adaptive.env import RiskAdaptiveEnv
from risk_adaptive.evaluate import run_episode
from risk_adaptive.wrapper import RiskAdaptiveWrapper


class IDMGapPolicy:
    def __init__(self, env):
        self.env = env

    def q_values(self, obs):
        ego = self.env.vehicle
        road = self.env.road
        lane = ego.lane_index
        target = ego.target_lane_index
        front, _ = road.neighbour_vehicles(ego, target)
        v = max(0.0, ego.speed)
        accel = 1.5 * (1.0 - (v / 30.0) ** 4)
        if front is not None:
            gap = max(0.1, ego.lane_distance_to(front) - (ego.LENGTH + front.LENGTH) / 2)
            desired = 2.0 + max(0.0, v * 1.5 + v * (v - front.speed) / (2 * (1.5 * 2) ** 0.5))
            accel -= 1.5 * (desired / gap) ** 2

        # Only request a new lane after reaching the previous lane center.
        _, lateral = road.network.get_lane(lane).local_coordinates(ego.position)
        scores = np.array([-3.0, 1.0, -3.0, 0.0, 0.0])
        if accel < -0.5:
            scores[4] = 2.0
        elif accel > 0.5:
            scores[3] = 2.0
        if lane != target or abs(lateral) > 0.5 or front is None or accel >= 0:
            return scores
        for action, offset in ((0, -1), (2, 1)):
            if obs[-5 + action] <= 0.5:
                continue
            adjacent = (lane[0], lane[1], lane[2] + offset)
            next_front, next_rear = road.neighbour_vehicles(ego, adjacent)
            front_speed = 30.0 if next_front is None else next_front.speed
            if front_speed < front.speed + 2.0:
                continue
            if next_front is not None:
                clearance = ego.lane_distance_to(next_front) - (ego.LENGTH + next_front.LENGTH) / 2
                if clearance < max(10.0, 2.0 + v * 1.5, 2.0 * (v - front_speed)):
                    continue
            if next_rear is not None:
                clearance = -ego.lane_distance_to(next_rear) - (ego.LENGTH + next_rear.LENGTH) / 2
                if clearance < max(8.0, 1.5 * (next_rear.speed - v)):
                    continue
            scores[action] = 3.0 + front_speed / 100.0
        return scores


def evaluate_batch(cases):
    config = method_config("A")
    config.method = "IDM_GAP"
    base = RiskAdaptiveEnv(project_config=config, split="final")
    env = RiskAdaptiveWrapper(base, config, filter_mode="none")
    policy = IDMGapPolicy(base)
    try:
        return [
            run_episode(env, policy, int(r["seed"]), r["scenario"], r["density"])[0]
            for r in cases
        ]
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit_episodes", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with args.audit_episodes.open(encoding="utf-8", newline="") as source:
        cases = [r for r in csv.DictReader(source)
                 if r["stage"] == "main" and r["label"] == "A" and r["model_seed"] == "0"]
    if len(cases) != 200:
        raise ValueError(f"Expected 200 paired cases, got {len(cases)}")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.workers == 1:
        rows = evaluate_batch(cases)
    else:
        batches = [cases[i::args.workers] for i in range(args.workers)]
        with ProcessPoolExecutor(args.workers) as pool:
            rows = [row for batch in pool.map(evaluate_batch, batches) for row in batch]
        rows.sort(key=lambda row: row["seed"])
    with args.output.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name in ("collision", "dangerous", "avg_speed"):
        print(name, np.mean([row[name] for row in rows]))


if __name__ == "__main__":
    main()

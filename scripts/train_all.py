"""Launch all training runs with staggered, CPU-friendly parallelism.

Budget: 100k steps x 3 seeds x 7 unique configs.  ``MULTI_DYNAMIC`` and
``D_DQN`` are evaluated from the ``D`` checkpoints, so they are not retrained.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(r"C:\Users\白浩然\Desktop\强化学习\期末项目")
PYTHON = sys.executable
RUNS_DIR = PROJECT / "runs"
LOG_DIR = Path(r"C:/tmp/ra_train_logs_100k")
STEPS = 100_000
MAX_WORKERS = 10
STAGGER_S = 20.0

RUNS: list[tuple[str, int, bool]] = []
for method in ("A", "B", "C", "D", "TTC_FIXED", "MULTI_FIXED"):
    for seed in (0, 1, 2):
        RUNS.append((method, seed, False))
for seed in (0, 1, 2):
    RUNS.append(("D_DDQN", seed, True))


def command(method: str, seed: int, double_dqn: bool) -> list[str]:
    if double_dqn:
        code = (
            "from risk_adaptive.config import method_config;"
            "from risk_adaptive.train import train;"
            "cfg=method_config('D', agent={'double_dqn': True});"
            "cfg.method='D_DDQN';"
            f"train('D_DDQN', {seed}, config=cfg, output_dir=r'{RUNS_DIR}', "
            f"total_steps={STEPS}, validate=True, verbose=True)"
        )
        return [PYTHON, "-c", code]
    return [
        PYTHON, "-m", "risk_adaptive.train",
        "--method", method,
        "--seed", str(seed),
        "--steps", str(STEPS),
        "--output", str(RUNS_DIR),
    ]


def environment() -> dict[str, str]:
    return {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }


def already_done(method: str, seed: int) -> bool:
    summary = RUNS_DIR / method / f"seed_{seed}" / "training_summary.json"
    if not summary.exists():
        return False
    try:
        import json

        payload = json.loads(summary.read_text(encoding="utf-8"))
        return int(payload.get("steps", 0)) >= STEPS
    except (OSError, ValueError):
        return False


def start(method: str, seed: int, double_dqn: bool) -> tuple[str, subprocess.Popen, object]:
    label = f"{method}_seed{seed}"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    handle = (LOG_DIR / f"{label}.log").open("w", encoding="utf-8")
    process = subprocess.Popen(
        command(method, seed, double_dqn),
        cwd=str(PROJECT),
        stdout=handle,
        stderr=subprocess.STDOUT,
        env=environment(),
    )
    print(f"[start] {label} pid={process.pid}", flush=True)
    return label, process, handle


def main() -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    pending = [run for run in RUNS if not already_done(run[0], run[1])]
    print(f"{len(RUNS) - len(pending)} already complete, launching {len(pending)} runs", flush=True)
    running: dict[str, tuple[subprocess.Popen, object]] = {}
    failures: list[str] = []
    while pending or running:
        while pending and len(running) < MAX_WORKERS:
            label, process, handle = start(*pending.pop(0))
            running[label] = (process, handle)
            if pending:
                time.sleep(STAGGER_S)
        time.sleep(10)
        for label in list(running):
            process, handle = running[label]
            code = process.poll()
            if code is None:
                continue
            handle.close()
            del running[label]
            print(f"[done] {label} exit={code}", flush=True)
            if code != 0:
                failures.append(label)
    print("FAILURES:", failures, flush=True)


if __name__ == "__main__":
    main()

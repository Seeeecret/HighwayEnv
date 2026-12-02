"""Launch the controlled 2x2 ablation and Double-DQN comparison.

Protocol: 100k environment steps per run, five seeds (0-4), five methods:

* A              : base reward, no screening, DQN
* B              : risk reward, no screening, DQN
* C              : base reward, fixed multi-factor screening, DQN
* D_FIXED        : risk reward, fixed multi-factor screening, DQN
* D_DDQN_FIXED   : risk reward, fixed multi-factor screening, Double DQN

The filtered arms all use the same ``fixed_multi`` screening rule, so the
risk-reward effect is not confounded with the filter type.  Dynamic screening
is evaluated separately from the shared B checkpoint at test time (identical
reward, model, seed and budget).

Seeds 0-2 of A/B/C were produced by the earlier 100k batch with byte-identical
training presets; they are copied into ``runs_controlled`` with a lineage file.
D_FIXED seeds 0-2 are copied from the earlier ``MULTI_FIXED`` preset, which is
configuration-equivalent to D_FIXED.  Missing runs are trained here.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(r"C:\Users\白浩然\Desktop\强化学习\期末项目")
PYTHON = sys.executable
RUNS_DIR = PROJECT / "runs_controlled"
LEGACY_RUNS = PROJECT / "runs"
LOG_DIR = Path(r"C:/tmp/ra_train_controlled")
STEPS = 100_000
SEEDS = (0, 1, 2, 3, 4)
METHODS = ("A", "B", "C", "D_FIXED", "D_DDQN_FIXED")
MAX_WORKERS = 10
STAGGER_S = 20.0

LEGACY_SOURCE = {
    ("A", 0): "A",
    ("A", 1): "A",
    ("A", 2): "A",
    ("B", 0): "B",
    ("B", 1): "B",
    ("B", 2): "B",
    ("C", 0): "C",
    ("C", 1): "C",
    ("C", 2): "C",
    ("D_FIXED", 0): "MULTI_FIXED",
    ("D_FIXED", 1): "MULTI_FIXED",
    ("D_FIXED", 2): "MULTI_FIXED",
}

RUNS = [(method, seed) for method in METHODS for seed in SEEDS]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def environment() -> dict[str, str]:
    return {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }


def target_dir(method: str, seed: int) -> Path:
    return RUNS_DIR / method / f"seed_{seed}"


def is_complete(directory: Path) -> bool:
    summary = directory / "training_summary.json"
    if not summary.exists() or not (directory / "last.pt").exists():
        return False
    try:
        payload = json.loads(summary.read_text(encoding="utf-8"))
        return int(payload.get("steps", 0)) >= STEPS
    except (OSError, ValueError):
        return False


def copy_legacy(method: str, seed: int) -> bool:
    source_method = LEGACY_SOURCE.get((method, seed))
    if source_method is None:
        return False
    source = LEGACY_RUNS / source_method / f"seed_{seed}"
    destination = target_dir(method, seed)
    if not is_complete(source):
        print(f"[legacy-missing] {source}", flush=True)
        return False
    if destination.exists():
        if is_complete(destination):
            return True
        shutil.rmtree(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, destination)
    manifest = {
        "method": method,
        "seed": seed,
        "source": str(source.relative_to(PROJECT)),
        "source_preset": source_method,
        "steps": STEPS,
        "same_training_preset": True,
        "sha256": {
            "last.pt": sha256(destination / "last.pt"),
            "best.pt": sha256(destination / "best.pt"),
            "config.json": sha256(destination / "config.json"),
            "training_summary.json": sha256(destination / "training_summary.json"),
        },
    }
    (destination / "lineage.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[copied] {method}/seed_{seed} <- {source_method}", flush=True)
    return True


def command(method: str, seed: int) -> list[str]:
    return [
        PYTHON,
        "-m",
        "risk_adaptive.train",
        "--method",
        method,
        "--seed",
        str(seed),
        "--steps",
        str(STEPS),
        "--output",
        str(RUNS_DIR),
    ]


def start(method: str, seed: int) -> tuple[str, subprocess.Popen, object]:
    label = f"{method}_seed{seed}"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    handle = (LOG_DIR / f"{label}.log").open("w", encoding="utf-8")
    process = subprocess.Popen(
        command(method, seed),
        cwd=str(PROJECT),
        stdout=handle,
        stderr=subprocess.STDOUT,
        env=environment(),
    )
    print(f"[start] {label} pid={process.pid}", flush=True)
    return label, process, handle


def main() -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    # Old-style copies first; these are instant and keep the queue accurate.
    for method, seed in RUNS:
        if (method, seed) in LEGACY_SOURCE:
            copy_legacy(method, seed)
    pending = [(method, seed) for method, seed in RUNS if not is_complete(target_dir(method, seed))]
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
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

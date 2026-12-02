"""Parallel evaluation orchestrator for all experiment stages.

Runs each (stage, run, seed) evaluation in a worker process, then reuses the
aggregation/comparison helpers from :mod:`risk_adaptive.experiments` to write
the same results layout as the built-in serial pipeline.
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

PROJECT = Path(r"C:\Users\白浩然\Desktop\强化学习\期末项目")
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from risk_adaptive.config import ProjectConfig, method_config
from risk_adaptive.evaluate import evaluate_agent, load_agent
from risk_adaptive.experiments import (
    _aggregate_rows,
    _comparison_row,
    _plot_bars,
    _plot_generalization,
    _plot_noise,
    _plot_sensitivity,
    _rows_from_result,
    _save_stage_comparisons,
    _sensitivity_variants,
    _write_training_outputs,
)
from risk_adaptive.metrics import save_episodes_csv, save_summary_rows
from risk_adaptive.utils import write_json

RUNS_DIR = PROJECT / "runs"
RESULTS_DIR = PROJECT / "results"
CACHE_DIR = RESULTS_DIR / "_eval_cache"
EPISODES = 50
ROBUST_EPISODES = 30
SENSITIVITY_EPISODES = 20
MAX_WORKERS = int(os.environ.get("RA_EVAL_WORKERS", "16"))


def _model_path(run: str, seed: int) -> Path:
    # Fixed-budget protocol: evaluate the final checkpoint.  The 40-episode
    # validation set is too noisy to select checkpoints without selection bias.
    return RUNS_DIR / run / f"seed_{seed}" / "last.pt"


def _job(
    stage: str,
    run: str,
    seed: int,
    config: ProjectConfig,
    scenarios: tuple[str, ...],
    *,
    filter_mode: str | None = None,
    noise: float = 0.0,
    behavior: str = "default",
    model_run: str | None = None,
    episodes: int = EPISODES,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "stage": stage,
        "run": run,
        "seed": int(seed),
        "config": config,
        "scenarios": tuple(scenarios),
        "filter_mode": filter_mode,
        "noise": float(noise),
        "behavior": behavior,
        "model_run": model_run or run,
        "episodes": int(episodes),
        "extra": dict(extra or {}),
    }


def build_jobs(seeds: tuple[int, ...]) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    base = method_config("D")
    test_scenarios = base.scenario.test_scenarios

    for method in ("A", "B", "C", "D"):
        for seed in seeds:
            jobs.append(
                _job("ablation", method, seed, method_config(method), test_scenarios)
            )

    for method in ("TTC_FIXED", "MULTI_FIXED", "MULTI_DYNAMIC"):
        # MULTI_DYNAMIC shares the exact method configuration and weights of D.
        model_run = "D" if method == "MULTI_DYNAMIC" else method
        for seed in seeds:
            jobs.append(
                _job(
                    "threshold", method, seed, method_config(method), test_scenarios,
                    model_run=model_run,
                )
            )

    dqn_config = method_config("D")
    dqn_config.method = "D_DQN"
    ddqn_config = method_config("D")
    ddqn_config.method = "D_DDQN"
    ddqn_config.agent.double_dqn = True
    for seed in seeds:
        # D_DQN has the same architecture/hyperparameters as D; D's weights are
        # the DQN ablation counterpart in the algorithm comparison.
        jobs.append(
            _job("algorithm", "D_DQN", seed, dqn_config, test_scenarios, model_run="D")
        )
        jobs.append(
            _job("algorithm", "D_DDQN", seed, ddqn_config, test_scenarios)
        )

    for seed in seeds:
        for behavior in ("default", "aggressive", "conservative"):
            config = method_config("D")
            config.scenario.densities["test"] = dict(config.scenario.densities["test"])
            jobs.append(
                _job(
                    "generalization", "D", seed, config, test_scenarios,
                    behavior=behavior, episodes=ROBUST_EPISODES,
                )
            )

    noise_scenarios = ("brake", "cutin", "density")
    for run in ("A", "D"):
        for seed in seeds:
            for noise in base.evaluation.noise_levels:
                jobs.append(
                    _job(
                        "noise", run, seed, method_config(run), noise_scenarios,
                        noise=noise, episodes=ROBUST_EPISODES,
                    )
                )

    for seed in seeds:
        for label, config in _sensitivity_variants(base):
            jobs.append(
                _job(
                    "sensitivity", label, seed, config, test_scenarios,
                    model_run="D", episodes=SENSITIVITY_EPISODES,
                )
            )

    mechanism_configs = {
        "A_filter_off": (method_config("A"), "none", "A"),
        "A_filter_on": (method_config("A"), "dynamic_multi", "A"),
        "D_filter_off": (method_config("D"), "none", "D"),
        "D_filter_on": (method_config("D"), "dynamic_multi", "D"),
    }
    for label, (config, filter_mode, model_run) in mechanism_configs.items():
        for seed in seeds:
            jobs.append(
                _job(
                    "mechanism", label, seed, config, test_scenarios,
                    filter_mode=filter_mode, model_run=model_run,
                )
            )
    return jobs


def _cache_key(job: dict[str, Any]) -> str:
    return (
        f"{job['stage']}__{job['run']}__seed{job['seed']}__n{job['noise']}__"
        f"{job['behavior']}__ep{job['episodes']}__{job['filter_mode'] or 'cfg'}"
    )


def _cache_path(job: dict[str, Any]) -> Path:
    return CACHE_DIR / f"{_cache_key(job)}.json"


def _model_mtime(job: dict[str, Any]) -> int:
    path = _model_path(job["model_run"], job["seed"])
    return path.stat().st_mtime_ns if path.exists() else 0


def _load_cached(job: dict[str, Any]) -> dict[str, Any] | None:
    path = _cache_path(job)
    if not path.exists():
        return None
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if cached.get("model_mtime") != _model_mtime(job):
        return None
    return {
        "job": job,
        "rows": cached.get("rows", []),
        "episodes": cached.get("episodes", []),
        "elapsed_s": cached.get("elapsed_s", 0.0),
        "error": cached.get("error"),
    }


def run_job(job: dict[str, Any]) -> dict[str, Any]:
    cached = _load_cached(job)
    if cached is not None:
        return cached
    model_path = _model_path(job["model_run"], job["seed"])
    if not model_path.exists():
        return {"job": job, "rows": [], "episodes": [], "error": f"missing {model_path}"}
    started = time.perf_counter()
    agent = load_agent(model_path, job["config"], seed=job["seed"])
    seed_offset = job["seed"] * job["episodes"] * len(job["scenarios"])
    result = evaluate_agent(
        agent,
        job["config"],
        split="test",
        episodes=job["episodes"],
        scenarios=job["scenarios"],
        noise=job["noise"],
        behavior=job["behavior"],
        filter_mode=job["filter_mode"],
        seed_offset=seed_offset,
    )
    rows = _rows_from_result(
        job["stage"],
        job["run"],
        job["seed"],
        result,
        {
            "noise": job["noise"],
            "behavior": job["behavior"],
            **job["extra"],
        },
    )
    payload = {
        "job": job,
        "rows": rows,
        "episodes": result["episodes"],
        "elapsed_s": time.perf_counter() - started,
        "error": None,
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    write_json(
        _cache_path(job),
        {
            "model_mtime": _model_mtime(job),
            "rows": rows,
            "episodes": result["episodes"],
            "elapsed_s": payload["elapsed_s"],
            "error": None,
        },
    )
    return payload


def _mechanism_comparisons(aggregate: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = [row for row in aggregate if row.get("scope") == "overall"]
    by_run = {row["run"]: row for row in rows}
    comparisons = []
    for base in ("A", "D"):
        off = by_run.get(f"{base}_filter_off")
        on = by_run.get(f"{base}_filter_on")
        if off and on:
            comparisons.append(
                _comparison_row("mechanism", off, on, f"{base}: filter on vs off")
            )
    return comparisons


def main() -> None:
    seeds = (0, 1, 2)
    jobs = build_jobs(seeds)
    print(f"built {len(jobs)} evaluation jobs", flush=True)
    for job in jobs:
        path = _model_path(job["model_run"], job["seed"])
        if not path.exists():
            print(f"[missing] {job['stage']} {job['run']} seed {job['seed']}: {path}", flush=True)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    collected: dict[str, list[dict[str, Any]]] = {}
    failures: list[dict[str, Any]] = []
    pending_jobs: list[dict[str, Any]] = []
    for job in jobs:
        cached = _load_cached(job)
        if cached is not None and not cached["error"] and cached["rows"]:
            collected.setdefault(job["stage"], []).append(cached)
        else:
            pending_jobs.append(job)
    cached_jobs = len(jobs) - len(pending_jobs)
    print(f"{cached_jobs} cached, {len(pending_jobs)} pending", flush=True)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(run_job, job): job for job in pending_jobs}
        for index, future in enumerate(as_completed(futures), start=1):
            job = futures[future]
            try:
                payload = future.result()
            except Exception as exc:  # keep the stage outputs even if one job dies
                failures.append(
                    {
                        "stage": job["stage"],
                        "run": job["run"],
                        "seed": job["seed"],
                        "noise": job["noise"],
                        "behavior": job["behavior"],
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                print(
                    f"[{index}/{len(pending_jobs)}] FAIL {job['stage']} {job['run']} seed {job['seed']} "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
                continue
            if payload["error"]:
                failures.append(
                    {
                        "stage": job["stage"],
                        "run": job["run"],
                        "seed": job["seed"],
                        "noise": job["noise"],
                        "behavior": job["behavior"],
                        "error": payload["error"],
                    }
                )
                print(f"[{index}/{len(pending_jobs)}] FAIL {job['stage']} {job['run']} seed {job['seed']}", flush=True)
                continue
            collected.setdefault(job["stage"], []).append(payload)
            print(
                f"[{index}/{len(pending_jobs)}] {job['stage']} {job['run']} seed {job['seed']} "
                f"noise={job['noise']} behavior={job['behavior']} "
                f"({payload['elapsed_s']:.1f}s)",
                flush=True,
            )

    summary: dict[str, Any] = {
        "seeds": list(seeds),
        "episodes": {
            "main": EPISODES,
            "robustness": ROBUST_EPISODES,
            "sensitivity": SENSITIVITY_EPISODES,
        },
        "stages": {},
        "comparisons": {},
        "failures": failures,
        "cached_jobs": cached_jobs,
        "evaluation_time_s": time.perf_counter() - started,
    }
    for stage, payloads in collected.items():
        rows = [row for payload in payloads for row in payload["rows"]]
        episodes = [episode for payload in payloads for episode in payload["episodes"]]
        stage_dir = RESULTS_DIR / stage
        save_episodes_csv(stage_dir / "episodes.csv", episodes)
        save_summary_rows(stage_dir / "summary.csv", rows)
        aggregate = _aggregate_rows(rows)
        save_summary_rows(stage_dir / "aggregate.csv", aggregate)
        if stage == "mechanism":
            comparisons = _mechanism_comparisons(aggregate)
            write_json(stage_dir / "aggregate.json", {"rows": aggregate, "comparisons": comparisons})
            save_summary_rows(stage_dir / "comparisons.csv", comparisons)
        else:
            comparisons = _save_stage_comparisons(stage, aggregate, RESULTS_DIR)
        summary["stages"][stage] = aggregate
        summary["comparisons"][stage] = comparisons
        if stage in {"ablation", "threshold", "algorithm", "mechanism"}:
            _plot_bars(aggregate, stage, stage_dir / "bars.png")
        elif stage == "noise":
            _plot_noise(aggregate, stage_dir / "noise.png")
        elif stage == "generalization":
            _plot_generalization(aggregate, stage_dir / "bars.png")
        elif stage == "sensitivity":
            _plot_sensitivity(aggregate, stage_dir / "sensitivity.png")
        print(f"[saved] {stage}: {len(rows)} rows, {len(episodes)} episodes", flush=True)

    _write_training_outputs(RUNS_DIR, RESULTS_DIR)
    write_json(RESULTS_DIR / "experiment_summary.json", summary)
    print(json.dumps({key: len(value) for key, value in summary["stages"].items()}, ensure_ascii=False), flush=True)
    print(f"failures={len(failures)}", flush=True)


if __name__ == "__main__":
    main()

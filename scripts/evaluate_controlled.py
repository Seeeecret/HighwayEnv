"""One-time final evaluation and validation-only secondary analyses.

Design (pre-specified before touching the 3000-3999 block):

* ``main``: A, B, C, D_FIXED, D_DDQN_FIXED native screening, 5 training seeds,
  50 episodes x 4 scenarios on the final block.
* ``filter``: the same B checkpoint evaluated with none / fixed_ttc /
  fixed_multi / dynamic_multi, and the same D_FIXED checkpoint evaluated with
  the same four modes.  Reward, weights, seed and budget are identical within
  each comparison; ``D_FIXED|none`` is the proposal's "switch the filter off on
  the complete model" control that separates policy competence from external
  protection.
* ``sensitivity``, ``weights``, ``noise``, ``generalization``: validation block
  1000-1999 only (20 episodes x 4 scenarios), so the final block is never
  reused for tuning.  ``weights`` varies the four risk component weights on the
  frozen D_FIXED checkpoint with the threshold held at 0.45.
"""
from __future__ import annotations

import argparse
import json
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

from risk_adaptive.config import ProjectConfig, method_config
from risk_adaptive.evaluate import evaluate_agent, load_agent
from risk_adaptive.metrics import save_episodes_csv, save_summary_rows
from risk_adaptive.utils import write_json

RUNS_DIR = PROJECT / "runs_controlled"
OUT_DIR = PROJECT / "results_controlled"
CACHE_DIR = OUT_DIR / "raw"
FINAL_EPISODES = 50
VAL_EPISODES = 20
MAIN_METHODS = ("A", "B", "C", "D_FIXED", "D_DDQN_FIXED")
SEEDS = (0, 1, 2, 3, 4)
SCENARIOS = ("normal", "brake", "cutin", "density")


def make_job(
    stage: str,
    label: str,
    model_run: str,
    seed: int,
    *,
    filter_mode: str | None = None,
    split: str = "final",
    episodes: int = FINAL_EPISODES,
    noise: float = 0.0,
    behavior: str = "default",
    tau0: float | None = None,
    weights: tuple[float, ...] | None = None,
    wkey: str = "",
) -> dict[str, Any]:
    config = method_config(model_run)
    config.method = label
    if tau0 is not None:
        config.risk.tau0 = float(tau0)
    if weights is not None:
        config.risk.weights = tuple(float(w) for w in weights)
    return {
        "stage": stage,
        "label": label,
        "model_run": model_run,
        "seed": int(seed),
        "filter_mode": filter_mode,
        "split": split,
        "episodes": int(episodes),
        "noise": float(noise),
        "behavior": behavior,
        "tau0": tau0,
        "weights": None if weights is None else [float(w) for w in weights],
        "wkey": wkey,
        "config": config,
        "scenarios": SCENARIOS,
    }


def build_jobs() -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for method in MAIN_METHODS:
        for seed in SEEDS:
            jobs.append(make_job("main", method, method, seed))

    b_modes = ("none", "fixed_ttc", "fixed_multi", "dynamic_multi")
    for mode in b_modes:
        for seed in SEEDS:
            jobs.append(
                make_job("filter", f"B|{mode}", "B", seed, filter_mode=mode)
            )
    for mode in ("none", "fixed_ttc", "fixed_multi", "dynamic_multi"):
        for seed in SEEDS:
            jobs.append(
                make_job(
                    "filter", f"D_FIXED|{mode}", "D_FIXED", seed, filter_mode=mode
                )
            )

    for tau in (0.25, 0.35, 0.45, 0.55, 0.65):
        for seed in SEEDS:
            jobs.append(
                make_job(
                    "sensitivity",
                    f"B_tau{tau:.2f}",
                    "B",
                    seed,
                    filter_mode="fixed_multi",
                    split="val",
                    episodes=VAL_EPISODES,
                    tau0=tau,
                )
            )

    # Risk-weight sensitivity on the validation block, same D_FIXED checkpoint
    # and same fixed_multi screening; only the component weights change.  The
    # frozen (0.4, 0.2, 0.2, 0.2) cell is the clean validation run already
    # scheduled below, so it is not repeated here.
    weight_schemes = {
        "equal": (0.25, 0.25, 0.25, 0.25),
        "ttc_heavy": (0.70, 0.10, 0.10, 0.10),
        "no_rear": (0.50, 0.20, 0.00, 0.30),
    }
    for wkey, weights in weight_schemes.items():
        for seed in SEEDS:
            jobs.append(
                make_job(
                    "weights",
                    f"D_FIXED_w_{wkey}",
                    "D_FIXED",
                    seed,
                    filter_mode="fixed_multi",
                    split="val",
                    episodes=VAL_EPISODES,
                    weights=weights,
                    wkey=wkey,
                )
            )

    # Clean validation baselines for the noise and behaviour comparisons.
    for method in ("A", "B", "C", "D_FIXED"):
        for seed in SEEDS:
            jobs.append(
                make_job(
                    "validation",
                    method,
                    method,
                    seed,
                    split="val",
                    episodes=VAL_EPISODES,
                )
            )

    for method in ("B", "D_FIXED"):
        for noise in (0.02, 0.05, 0.10):
            for seed in SEEDS:
                jobs.append(
                    make_job(
                        "noise",
                        f"{method}_noise{noise:.2f}",
                        method,
                        seed,
                        split="val",
                        episodes=VAL_EPISODES,
                        noise=noise,
                    )
                )

    for method in ("B", "C", "D_FIXED"):
        for behavior in ("aggressive", "conservative"):
            for seed in SEEDS:
                jobs.append(
                    make_job(
                        "generalization",
                        f"{method}_{behavior}",
                        method,
                        seed,
                        split="val",
                        episodes=VAL_EPISODES,
                        behavior=behavior,
                    )
                )
    return jobs


def cache_path(job: dict[str, Any]) -> Path:
    tau = "none" if job["tau0"] is None else f"{job['tau0']:.2f}"
    key = (
        f"{job['stage']}__{job['label'].replace('|', '-')}__s{job['seed']}__"
        f"{job['split']}__n{job['noise']:.2f}__{job['behavior']}__"
        f"ep{job['episodes']}__{job['filter_mode'] or 'cfg'}__tau{tau}"
    )
    # Appended only for weight variants so every pre-existing cache keeps its
    # exact file name and is not re-evaluated.
    if job.get("wkey"):
        key = f"{key}__w{job['wkey']}"
    return CACHE_DIR / f"{key}.json"


def model_path(job: dict[str, Any]) -> Path:
    return RUNS_DIR / job["model_run"] / f"seed_{job['seed']}" / "last.pt"


def run_job(job: dict[str, Any], force: bool = False) -> dict[str, Any]:
    path = model_path(job)
    if not path.exists():
        return {"job": job, "error": f"missing {path}"}
    cached = cache_path(job)
    mtime = path.stat().st_mtime_ns
    if cached.exists() and not force:
        try:
            payload = json.loads(cached.read_text(encoding="utf-8"))
            if payload.get("model_mtime") == mtime:
                return {
                    "job": job,
                    "episodes": payload["episodes"],
                    "elapsed_s": payload.get("elapsed_s", 0.0),
                    "error": None,
                    "cached": True,
                }
        except (OSError, ValueError):
            pass

    started = time.perf_counter()
    config: ProjectConfig = job["config"]
    agent = load_agent(path, config, seed=job["seed"])
    result = evaluate_agent(
        agent,
        config,
        split=job["split"],
        episodes=job["episodes"],
        scenarios=job["scenarios"],
        noise=job["noise"],
        behavior=job["behavior"],
        filter_mode=job["filter_mode"],
    )
    for episode in result["episodes"]:
        episode["stage"] = job["stage"]
        episode["label"] = job["label"]
        episode["model_run"] = job["model_run"]
        episode["model_seed"] = job["seed"]
        episode["filter_mode"] = result["filter_mode"]
        episode["tau0"] = "" if job["tau0"] is None else float(job["tau0"])
    elapsed = time.perf_counter() - started
    write_json(
        cached,
        {
            "model_mtime": mtime,
            "elapsed_s": elapsed,
            "episodes": result["episodes"],
            "summary": result["summary"],
            "by_scenario": result["by_scenario"],
        },
    )
    return {
        "job": job,
        "episodes": result["episodes"],
        "elapsed_s": elapsed,
        "error": None,
        "cached": False,
    }


def rebuild_outputs() -> None:
    """Rebuild the flat CSVs from every completed cache, not only this run.

    Stages are often run in separate invocations (e.g. the 140 main/secondary
    jobs first, then the 20 validation jobs).  Writing only the current
    payloads would silently drop the earlier stages, so the canonical outputs
    are always reconstructed from the on-disk cache.
    """
    from risk_adaptive.metrics import summarize_episodes

    episodes: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    completed = 0
    for job in build_jobs():
        path = cache_path(job)
        if not path.exists():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"[skip] unreadable cache {path.name}: {exc!r}", flush=True)
            continue
        model = model_path(job)
        if not model.exists() or payload.get("model_mtime") != model.stat().st_mtime_ns:
            print(f"[skip] stale cache {path.name}", flush=True)
            continue
        cell = payload["episodes"]
        if not cell:
            continue
        # Provenance column: only the ``weights`` stage overrides the frozen
        # risk weights, and the value is recorded on every row so that the CSV
        # stays self-describing.  This does not change any metric.
        weights_label = ""
        if job.get("weights") is not None:
            weights_label = ",".join(f"{float(w):g}" for w in job["weights"])
        for episode in cell:
            episode["risk_weights"] = weights_label
        episodes.extend(cell)
        summary = summarize_episodes(cell, label=job["label"])
        rows.append(
            {
                "stage": job["stage"],
                "label": job["label"],
                "model_run": job["model_run"],
                "model_seed": job["seed"],
                "split": job["split"],
                "filter_mode": cell[0]["filter_mode"],
                "tau0": "" if job["tau0"] is None else job["tau0"],
                "weights": job.get("weights"),
                "noise": job["noise"],
                "behavior": job["behavior"],
                "episodes": len(cell),
                **summary,
            }
        )
        completed += 1
    save_episodes_csv(OUT_DIR / "episodes.csv", episodes)
    save_summary_rows(OUT_DIR / "summary_by_seed.csv", rows)
    print(
        f"wrote {len(episodes)} episodes and {len(rows)} seed-level summaries "
        f"from {completed} cached jobs",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled final evaluation.")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--only", default=None, help="Comma-separated stages")
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--rebuild-only",
        action="store_true",
        help="Rebuild episodes.csv from the cache without running new jobs.",
    )
    args = parser.parse_args()
    if args.rebuild_only:
        rebuild_outputs()
        return
    seeds = {int(item) for item in args.seeds.split(",") if item.strip()}
    stages = {item.strip() for item in args.only.split(",")} if args.only else None
    jobs = [
        job
        for job in build_jobs()
        if job["seed"] in seeds and (stages is None or job["stage"] in stages)
    ]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"running {len(jobs)} jobs with {args.workers} workers", flush=True)
    payloads: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_job, job, args.force): job for job in jobs}
        for index, future in enumerate(as_completed(futures), start=1):
            job = futures[future]
            try:
                payload = future.result()
            except Exception as exc:  # noqa: BLE001
                print(f"[failed] {job['label']} seed {job['seed']}: {exc!r}", flush=True)
                raise
            payloads.append(payload)
            if payload.get("error"):
                print(f"[error] {job['label']} seed {job['seed']}: {payload['error']}", flush=True)
            else:
                print(
                    f"[{index}/{len(jobs)}] {job['stage']} {job['label']} seed {job['seed']} "
                    f"({payload['elapsed_s']:.0f}s{', cached' if payload.get('cached') else ''})",
                    flush=True,
                )
    rebuild_outputs()
    write_json(
        OUT_DIR / "jobs.json",
        [
            {
                "stage": job["stage"],
                "label": job["label"],
                "model_run": job["model_run"],
                "seed": job["seed"],
                "split": job["split"],
                "episodes": job["episodes"],
                "filter_mode": job["filter_mode"],
                "tau0": job["tau0"],
                "weights": job.get("weights"),
                "noise": job["noise"],
                "behavior": job["behavior"],
            }
            for job in build_jobs()
        ],
    )


if __name__ == "__main__":
    main()

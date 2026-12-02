"""Reuse the main-arm evaluations for the two identical filter controls.

``B|none`` in the filter stage is the same checkpoint, seed, split, filter and
test episodes as the main ``B`` arm.  Likewise ``D_FIXED|fixed_multi`` is the
same evaluation as main ``D_FIXED``.  Running them twice would only duplicate
work; this helper writes the filter-stage cache from the completed main cache
after relabelling the episode metadata.  The underlying episodes are not
regenerated or altered.

Run after the corresponding main caches exist::

    D:/Anaconda/python.exe scripts/mirror_shared_filter_caches.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT = Path(r"C:\Users\白浩然\Desktop\强化学习\期末项目")
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from risk_adaptive.metrics import summarize_by_scenario, summarize_episodes

sys.path.insert(0, str(PROJECT / "scripts"))
import evaluate_controlled as ec  # noqa: E402

PAIRS = (("B", "none"), ("D_FIXED", "fixed_multi"))


def find_job(stage: str, label: str, seed: int) -> dict[str, Any]:
    for job in ec.build_jobs():
        if job["stage"] == stage and job["label"] == label and job["seed"] == seed:
            return job
    raise KeyError((stage, label, seed))


def mirror(model_run: str, mode: str) -> int:
    written = 0
    for seed in range(5):
        main_job = find_job("main", model_run, seed)
        filter_label = f"{model_run}|{mode}"
        filter_job = find_job("filter", filter_label, seed)
        source = ec.cache_path(main_job)
        target = ec.cache_path(filter_job)
        if target.exists():
            continue
        if not source.exists():
            print(f"skip {filter_label} seed {seed}: main cache missing")
            continue
        payload = json.loads(source.read_text(encoding="utf-8"))
        model = ec.model_path(main_job)
        if not model.exists() or payload.get("model_mtime") != model.stat().st_mtime_ns:
            print(f"skip {filter_label} seed {seed}: main cache stale")
            continue
        episodes = []
        for episode in payload["episodes"]:
            item = dict(episode)
            item["stage"] = "filter"
            item["label"] = filter_label
            item["model_run"] = model_run
            item["model_seed"] = seed
            item["filter_mode"] = mode
            episodes.append(item)
        mirrored = {
            "model_mtime": payload["model_mtime"],
            "elapsed_s": 0.0,
            "episodes": episodes,
            "summary": summarize_episodes(episodes, label=filter_label),
            "by_scenario": summarize_by_scenario(episodes),
            "mirrored_from": str(source.relative_to(ec.OUT_DIR)),
        }
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(mirrored, ensure_ascii=False), encoding="utf-8"
        )
        print(f"mirrored {filter_label} seed {seed} <- {source.name}")
        written += 1
    return written


def main() -> None:
    total = sum(mirror(model, mode) for model, mode in PAIRS)
    print(f"wrote {total} mirrored filter caches")


if __name__ == "__main__":
    main()

"""Assemble the auditable deliverable bundle.

The bundle contains the frozen code archive, model weights and per-run
configs, episode-level evaluation data, statistical analysis, figures, the
report and a local policy replay.  Every file is listed with its SHA256.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT = Path(r"C:\Users\白浩然\Desktop\强化学习\期末项目")
RUNS = PROJECT / "runs_controlled"
RESULTS = PROJECT / "results_controlled"
PREDICTION = PROJECT / "results_prediction"
REPORT = PROJECT / "report" / "期末报告.docx"
FIGURES = RESULTS / "figures"
PRED_FIGURES = PREDICTION / "figures"
AUDIT = PROJECT / "audit"
STAGE_NAME = "风险自适应驾驶决策_审计包"
METHODS = ("A", "B", "C", "D_FIXED", "D_DDQN_FIXED")
FROZEN_COMMIT = "92eb574c4739"
KEEP_RUN_FILES = (
    "last.pt",
    "best.pt",
    "config.json",
    "training_summary.json",
    "validation.json",
    "train_log.csv",
    "episodes.jsonl",
    "lineage.json",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git(*args: str) -> str:
    # The diff captured here spans report Markdown, i.e. non-ASCII bytes that
    # the Windows GBK default codec cannot decode.
    return subprocess.check_output(
        ["git", *args], cwd=PROJECT, text=True, encoding="utf-8", errors="replace"
    ).strip()


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def environment_text() -> str:
    lines = [
        "任务：基于 HighwayEnv 的风险自适应强化学习驾驶决策与鲁棒性评测",
        f"生成时间（UTC）：{datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"操作系统：{platform.platform()}",
        f"处理器：{platform.processor() or os.environ.get('PROCESSOR_IDENTIFIER', 'unknown')}",
        f"Python：{sys.version.replace(chr(10), ' ')}",
        f"Python 可执行文件：{sys.executable}",
        "",
        "关键依赖：",
    ]
    import gymnasium
    import highway_env
    import matplotlib
    import numpy
    import scipy
    import torch

    lines.extend(
        [
            f"highway-env=={highway_env.__version__}",
            f"gymnasium=={gymnasium.__version__}",
            f"torch=={torch.__version__}",
            f"numpy=={numpy.__version__}",
            f"scipy=={scipy.__version__}",
            f"matplotlib=={matplotlib.__version__}",
        ]
    )
    lines.extend(["", "pip freeze：", ""])
    try:
        freeze = subprocess.check_output(
            [sys.executable, "-m", "pip", "freeze"],
            text=True,
            timeout=120,
            # pip echoes already-installed paths, which on this machine contain
            # non-ASCII segments that the GBK default codec cannot decode.
            encoding="utf-8",
            errors="replace",
        )
        lines.append(freeze.strip())
    except Exception as exc:  # noqa: BLE001
        lines.append(f"pip freeze failed: {exc!r}")
    return "\n".join(lines) + "\n"


def protocol_payload(commit: str, analysis: dict[str, Any] | None = None, frozen: str = FROZEN_COMMIT) -> dict[str, Any]:
    targets = (analysis or {}).get("targets", {})
    target_verdicts = {
        label: {
            "collision_change": targets.get(label, {}).get("collision_change"),
            "speed_change": targets.get(label, {}).get("speed_change"),
            "collision_target_met": targets.get(label, {}).get("collision_ok"),
            "speed_target_met": targets.get(label, {}).get("speed_ok"),
            "verdict": targets.get(label, {}).get("verdict"),
        }
        for label in ("C", "D_FIXED", "D_DDQN_FIXED")
    }
    # The pre-specified sentence assumed C and D_DDQN would reach the -20%
    # collision target.  The final controlled test does not support that
    # premise, so the protocol records a data-driven verdict instead of
    # asserting an outcome that the numbers contradict.
    def _change(label: str) -> str:
        value = targets.get(label, {}).get("collision_change")
        return "—" if value is None else f"{value * 100:+.1f}%"

    if target_verdicts and all(
        target_verdicts.get(label, {}).get("collision_change") is not None
        for label in ("C", "D_FIXED", "D_DDQN_FIXED")
    ):
        met = [
            label
            for label in ("C", "D_FIXED", "D_DDQN_FIXED")
            if target_verdicts[label].get("collision_target_met")
            and target_verdicts[label].get("speed_target_met")
        ]
        met_text = "、".join(met) if met else "无"
        target_sentence = (
            "D（风险奖励+动态多因素筛选）没有独立的最终测试结果，未完成开题量化目标；"
            f"在受控主消融中，C、D_FIXED 与 D_DDQN_FIXED 的碰撞率较 A 分别变化 "
            f"{_change('C')}、{_change('D_FIXED')}、{_change('D_DDQN_FIXED')}，"
            f"同时达到碰撞率下降 20% 与速度下降不超过 10% 两项阈值的方法为：{met_text}。"
            "这些方法均使用固定多因素筛选，因此上述结果不能证明动态筛选优于固定筛选。"
        )
    else:
        target_sentence = (
            "D（风险奖励+动态多因素筛选）没有独立的最终测试结果，未完成开题量化目标；"
            "受控主消融的最终测试结果见 results/analysis/analysis.json，"
            "不能据此证明动态筛选优于固定筛选。"
        )
    return {
        "project": "基于 HighwayEnv 的风险自适应强化学习驾驶决策与鲁棒性评测",
        "code_commit": commit,
        "frozen_protocol_commit": frozen,
        "post_hoc_arms": [
            "filter|D_FIXED|none",
            "filter|D_FIXED|fixed_ttc",
            "weights|D_FIXED_w_equal",
            "weights|D_FIXED_w_ttc_heavy",
            "weights|D_FIXED_w_no_rear",
        ],
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_protocol": {
            "train_seed_block": [0, 999],
            "training_seeds": [0, 4],
            "validation_seeds": [1000, 1999],
            "final_test_block": [3000, 3999],
            "final_test_used": [3000, 3199],
            "prediction_seed_block": [4000, 4499],
            "prediction_used": [4000, 4031],
            "retired_old_test_seeds": [2000, 2999],
            "final_test_used_once": True,
            "tuning_split": "validation only",
        },
        "training": {
            "steps": 100000,
            "seeds": [0, 1, 2, 3, 4],
            "methods": list(METHODS),
            "checkpoint": "last.pt",
            "selection": "fixed budget; no test-based checkpoint selection",
            "gamma": 0.99,
            "learning_rate": 0.0005,
            "batch_size": 64,
            "replay_size": 100000,
            "target_sync_steps": 1000,
            "epsilon": "1.0 -> 0.05 over the first 30% of training",
        },
        "main_evaluation": {
            "episodes_per_scenario": 50,
            "scenarios": ["normal", "brake", "cutin", "density"],
            "episodes_per_method": 200,
            "training_seeds": 5,
            "episodes_per_method_total": 1000,
        },
        "same_checkpoint_filter_comparison": {
            "B_modes": ["none", "fixed_ttc", "fixed_multi", "dynamic_multi"],
            "D_FIXED_modes": ["none", "fixed_ttc", "fixed_multi", "dynamic_multi"],
            "note": "reward, weights, training seed, budget and test episodes identical within each row",
            "post_hoc_arms": (
                "D_FIXED|none and D_FIXED|fixed_ttc were evaluated after the protocol "
                "snapshot, on the same frozen checkpoints and the same final test "
                "episodes; they close the 开题 control 'switch screening off on the "
                "complete model'. No previously reported number changes."
            ),
            "reused_evaluations": (
                "B|none and D_FIXED|fixed_multi are the same checkpoint/seed/test "
                "episodes as the corresponding main arms; their filter-stage rows "
                "are relabelled copies of the main evaluations, not a second run."
            ),
        },
        "risk_weight_sensitivity": {
            "checkpoint": "D_FIXED",
            "split": "validation (seeds 1000-1999, 20 episodes x 4 scenarios per seed)",
            "screening": "fixed_multi with tau0 = 0.45 held constant",
            "frozen_weights_TTC_gap_rear_conflict": [0.4, 0.2, 0.2, 0.2],
            "schemes": {
                "equal": [0.25, 0.25, 0.25, 0.25],
                "ttc_heavy": [0.7, 0.1, 0.1, 0.1],
                "no_rear": [0.5, 0.2, 0.0, 0.3],
            },
            "note": (
                "Post-hoc extension on the validation block only; the final test block "
                "was not re-used. Weights change the risk score, not the trained policy."
            ),
        },
        "prediction_validation": {
            "rows": "all legal candidate actions in states visited by the fixed B policy",
            "horizon_s": 2.0,
            "rollout": "execute candidate action once, then IDLE for 9 policy steps",
            "label": "crash or same/target-lane TTC < 2 s or lateral overlap with gap < 5 m",
            "lane_change_front": "gap < 10 m or TTC < 2 s",
            "lane_change_rear": "gap < 6 m or rear TTC < 1 s",
            "operating_threshold": 0.45,
            "bootstrap": "500 cluster bootstrap over training seeds and episodes",
        },
        "statistics": {
            "primary_unit": "training seed",
            "interval": "hierarchical cluster bootstrap over training seeds and episodes",
            "main_resamples": 2000,
            "prediction_resamples": 500,
            "sensitivity_resamples": 1500,
            "also_reported": "seed mean with t interval (5 seeds, df=4)",
        },
        "target_rule": {
            "collision_reduction_vs_A": ">= 20%",
            "speed_reduction_vs_A": "<= 10%",
            "methods_evaluated": target_verdicts,
            "required_interpretation": target_sentence,
            "note": (
                "开题中的 D 指“风险奖励 + 动态多因素筛选”的完整方法。本轮受控主消融"
                "把完整方法固定为 D_FIXED（风险奖励 + 固定多因素筛选），动态筛选只在"
                "同一 D_FIXED 检查点上作为测试期对照；因此 D 本身没有独立的 100k 步训练"
                "与最终测试结果，不能用 D_FIXED 的数值替代 D 宣称动态方法达标。"
            ),
        },
    }


def copy_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def copy_tree_files(source: Path, destination: Path, patterns: tuple[str, ...]) -> None:
    if not source.exists():
        return
    for pattern in patterns:
        for path in source.glob(pattern):
            if path.is_file():
                copy_file(path, destination / path.name)


def build(stage: Path, commit: str, base_commit: str) -> None:
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    code_dir = stage / "code"
    code_dir.mkdir()
    archive = code_dir / f"source_{commit}.zip"
    subprocess.check_call(
        ["git", "archive", "--format=zip", f"--output={archive}", commit], cwd=PROJECT
    )
    patch = git("diff", f"{base_commit}..{commit}", "--", "scripts", "report")
    write_text(
        code_dir / "post_hoc_extension.patch",
        f"# git diff {base_commit}..{commit} -- scripts report\n{patch}",
    )

    weights = stage / "weights"
    for method in METHODS:
        for seed in range(5):
            source = RUNS / method / f"seed_{seed}"
            for name in KEEP_RUN_FILES:
                path = source / name
                if path.exists():
                    copy_file(path, weights / method / f"seed_{seed}" / name)
            summary_path = source / "training_summary.json"
            config_path = source / "config.json"
            if summary_path.exists() and config_path.exists():
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                effective = json.loads(config_path.read_text(encoding="utf-8"))
                effective["method"] = method
                effective["seed"] = seed
                effective["train"]["total_steps"] = int(summary["steps"])
                effective["_note"] = (
                    "config.json 是训练预设的原样记录；部分早期 run 的模板仍写着 "
                    "total_steps=200000，而训练入口通过 --steps 100000 覆盖。"
                    "本文件把 training_summary.json 中记录的生效步数写回，"
                    "供审计与复现使用；不修改原始 config.json。"
                )
                write_text(
                    weights / method / f"seed_{seed}" / "config_effective.json",
                    json.dumps(effective, ensure_ascii=False, indent=2) + "\n",
                )
    write_text(
        weights / "SEEDS.csv",
        "method,seed,steps,training_time_s,final_loss\n"
        + "\n".join(
            f"{method},{seed},"
            f"{json.loads((RUNS / method / f'seed_{seed}' / 'training_summary.json').read_text(encoding='utf-8'))['steps']},"
            f"{json.loads((RUNS / method / f'seed_{seed}' / 'training_summary.json').read_text(encoding='utf-8'))['training_time_s']},"
            f"{json.loads((RUNS / method / f'seed_{seed}' / 'training_summary.json').read_text(encoding='utf-8'))['final_loss']}"
            for method in METHODS
            for seed in range(5)
        )
        + "\n",
    )

    copy_file(RESULTS / "episodes.csv", stage / "results" / "episodes.csv")
    copy_file(RESULTS / "summary_by_seed.csv", stage / "results" / "summary_by_seed.csv")
    copy_file(RESULTS / "jobs.json", stage / "results" / "jobs.json")
    copy_tree_files(RESULTS / "analysis", stage / "results" / "analysis", ("*",))
    copy_tree_files(FIGURES, stage / "results" / "figures", ("*.png", "*.mp4"))

    copy_file(PREDICTION / "candidate_labels.csv", stage / "prediction" / "candidate_labels.csv")
    copy_tree_files(PREDICTION / "analysis", stage / "prediction" / "analysis", ("*",))
    copy_tree_files(PRED_FIGURES, stage / "prediction" / "figures", ("*.png",))
    if (PREDICTION / "labels_protocol.json").exists():
        copy_file(PREDICTION / "labels_protocol.json", stage / "prediction" / "labels_protocol.json")

    copy_file(REPORT, stage / "report" / REPORT.name)
    # Ship exactly the two replays the report cites.  ``visualizations/`` also
    # holds exploratory renders (e.g. cutin seed 3100/3101) whose model seed or
    # protocol predates the frozen run, so they cannot be matched to an
    # ``episodes.csv`` row; shipping them would raise more questions than it answers.
    delivered_replays = ("D_FIXED_cutin_seed3102", "D_FIXED_density_seed3181")
    found = {path.parent.name for path in (PROJECT / "visualizations").rglob("policy.mp4")}
    missing = [name for name in delivered_replays if name not in found]
    if missing:
        raise SystemExit(f"delivered replay directories missing: {missing}")
    for name in delivered_replays:
        directory = PROJECT / "visualizations" / name
        for path in sorted(directory.iterdir()):
            if path.is_file():
                copy_file(path, stage / "video" / directory.name / path.name)
    # Keep the exact replay file referenced by report figure 7-14 under the
    # name used in the report, alongside the per-seed visualization folder.
    for name in ("replay_cutin_3102.mp4",):
        source = FIGURES / name
        if source.exists():
            copy_file(source, stage / "video" / name)

    analysis_path = RESULTS / "analysis" / "analysis.json"
    analysis = (
        json.loads(analysis_path.read_text(encoding="utf-8"))
        if analysis_path.exists()
        else None
    )
    write_text(stage / "ENVIRONMENT.txt", environment_text())
    write_text(
        stage / "PROTOCOL.json",
        json.dumps(protocol_payload(commit, analysis, base_commit), ensure_ascii=False, indent=2) + "\n",
    )
    write_text(
        stage / "COMMIT.txt",
        f"audit_commit={commit}\nfrozen_protocol_commit={base_commit}\n",
    )

    readme = f"""# 审计包说明

本目录是《基于 HighwayEnv 的风险自适应强化学习驾驶决策与鲁棒性评测》的完整可审计交付物，生成于 {datetime.now().strftime('%Y-%m-%d %H:%M')}。

## 1. 代码

- 本轮审计包对应的代码 commit：`{commit}`；预注册协议冻结时的 commit：`{base_commit}`。
- `code/source_{commit}.zip` 是 `git archive` 导出的完整源码快照，包含 `risk_adaptive/`、`scripts/`、`tests/`、`highway_env/` 与报告 Markdown。
- 上游 HighwayEnv 的 `LICENSE` 与 `CITATION.cff` 原样保留在同一快照内；本项目新增代码集中在 `risk_adaptive/` 与 `scripts/`，未改写上游许可。
- 快照的 `report/` 同时含有历史文件：交付依据是 `期末报告_v2.md`（本包 `report/期末报告.docx` 由它渲染），同目录的 `期末报告.md` 是协议冻结前的草稿，保留只为追溯，不用于核对任何数字。
- `code/post_hoc_extension.patch` 是 `{base_commit}..{commit}` 在 `scripts/` 与 `report/` 上的差异。预注册的主消融、同检查点筛选（B 四态与 `D_FIXED|fixed_multi`/`D_FIXED|dynamic_multi`）、阈值/噪声/行为实验由 `{base_commit}` 产出；补做的 `D_FIXED|none`、`D_FIXED|fixed_ttc` 与风险权重敏感性由 `{commit}` 产出。补丁只增加评测臂与报表渲染，不修改统计口径、奖励定义或已冻结的数据划分。
- 训练和评测入口、数据划分、筛选定义与统计口径见 `PROTOCOL.json`。
- `SHA256SUMS.txt` 覆盖本包内除自身以外的全部文件（含本 README）。

## 2. 权重与配置

- `weights/<方法>/seed_<s>/last.pt`：最终测试实际加载的检查点。
- `best.pt`、`config.json`、`training_summary.json`、`train_log.csv`、`episodes.jsonl` 一并保留，便于复核训练过程。
- `weights/SEEDS.csv` 列出 25 次训练的步数、耗时与末次损失。所有 run 均为 100000 步、种子 0–4。
- 权重与逐回合数据的 SHA256 在 `SHA256SUMS.txt`。

## 3. 结果

- `results/episodes.csv`：最终测试与验证阶段逐回合记录，含 `stage`、`label`、`model_seed`、`scenario`、`filter_mode`、`tau0`、`risk_weights`（仅风险权重敏感性行非空）、碰撞、速度、筛选/干预/回退、TTC 等字段。`stage` 取值 main、filter、validation、sensitivity、noise、generalization、weights。
- `results/summary_by_seed.csv`：按“方法 × 训练种子”汇总。
- `results/analysis/analysis.json` 与 `analysis.md`：两级聚类 bootstrap、配对差值、目标核对、敏感性、噪声与泛化。
- `results/figures/*.png`：报告图的数据源。
- `prediction/candidate_labels.csv`：固定 B 策略访问状态下的全部合法候选动作，共 5 个模型种子；标签来自 2 s 反事实回放。
- `prediction/analysis/`：PR-AUC、ROC-AUC、召回率、误报率及聚类区间，单列变道目标车道前/后车。

## 4. 数据划分

- 训练 0–999；验证 1000–1999；最终测试块 3000–3999，主分析实际使用 3000–3199；独立预测验证块 4000–4499，实际使用 4000–4031。
- 旧测试块 2000–2999 已停用，避免在旧结果上反复调参。
- 阈值敏感性、噪声与交通行为实验全部在验证块完成；最终测试块不参与调参或检查点选择。

## 5. 配置口径

- `weights/<方法>/seed_<s>/config.json` 是训练预设的原样记录。A/B/C/D_FIXED 的早期 run 模板中仍写着 `total_steps=200000`，但训练入口实际以 `--steps 100000` 覆盖；生效值见同一目录的 `config_effective.json`、`training_summary.json` 与 `train_log.csv`。这里没有改写原始 `config.json`，以免掩盖历史。
- `D_FIXED` 的训练源目录为等价的 `MULTI_FIXED` 预设（风险奖励 + `fixed_multi` + DQN）；`lineage.json` 记录了来源与权重 SHA256。

## 6. 复现

```bash
D:/Anaconda/python.exe scripts/train_controlled.py
D:/Anaconda/python.exe scripts/evaluate_controlled.py --workers 10
D:/Anaconda/python.exe scripts/evaluate_controlled.py --only validation --workers 4
D:/Anaconda/python.exe scripts/evaluate_controlled.py --only sensitivity --workers 4
D:/Anaconda/python.exe scripts/evaluate_controlled.py --only noise,generalization --workers 4
D:/Anaconda/python.exe scripts/evaluate_controlled.py --only filter,weights --workers 10
D:/Anaconda/python.exe scripts/evaluate_controlled.py --rebuild-only
D:/Anaconda/python.exe scripts/build_prediction_validation.py --seeds 0,1,2,3,4 --episodes 8
D:/Anaconda/python.exe scripts/analyze_controlled.py
D:/Anaconda/python.exe scripts/analyze_prediction.py
D:/Anaconda/python.exe scripts/make_controlled_figures.py
D:/Anaconda/python.exe -m risk_adaptive.visualize --model runs_controlled/D_FIXED/seed_0/last.pt --method D_FIXED --scenario cutin --seed 3102 --split final --density high --out visualizations
D:/Anaconda/python.exe -m risk_adaptive.visualize --model runs_controlled/D_FIXED/seed_0/last.pt --method D_FIXED --scenario density --seed 3181 --split final --density high --out visualizations
D:/Anaconda/python.exe scripts/build_audit.py
```

## 7. 视频

- `video/` 内为本地策略回放 MP4/GIF，由 `risk_adaptive/visualize.py` 渲染；未上传到任何外部平台。
- 报告图7-14（成功案例，无碰撞）对应的文件为 `video/replay_cutin_3102.mp4` 与 `video/D_FIXED_cutin_seed3102/policy.mp4`（两者内容相同），逐决策记录在 `video/D_FIXED_cutin_seed3102/decisions.csv`。
- 报告图7-15（失败案例，高密度碰撞）对应 `video/D_FIXED_density_seed3181/`：90个决策步、18.0 s时碰撞、最小TTC 0.136 s，筛选介入26次、回退1次；`decisions.csv` 的 `components` 列可直接核对第89–90步的TTC分量为0、加权风险0.372/0.381低于阈值0.45。该回合唯一一次回退在第41步（安全集为空、取风险最小的保持动作，风险0.558越过τ，而那一步真实TTC为34.2 s），即报告图7-15风险曲线上唯一越过阈值的尖峰。
- 两条回放都由 `risk_adaptive.visualize` 在冻结检查点 `weights/D_FIXED/seed_0/last.pt` 上重新生成，`summary.json` 与 `results/episodes.csv` 中对应行逐项一致（回合、碰撞、最小TTC、平均速度、变道次数）。
- 本包只收录报告引用的这两条回放。工作目录 `visualizations/` 下另有 cutin seed 3100/3101 等探索性渲染，其加载的检查点或协议早于冻结运行，无法与 `episodes.csv` 的任何一行对上，因此不随包提供，以免被误读为报告数据的来源。
- 回放标注：候选动作 Q 值、所选动作、四类风险分量、动态阈值、允许/屏蔽动作、回退标志。

## 8. 已知边界

- CPU-only，单次训练约 70–100 min；5 个训练种子足以报告种子间变异，但不足以支撑强显著性主张。
- 最终测试块对每个预注册配置只运行一次；同检查点筛选切换与风险权重敏感性都在同一批冻结检查点上进行，不用于模型选择。其中 `D_FIXED|none`、`D_FIXED|fixed_ttc` 与权重敏感性是协议冻结、首轮分析完成之后的补做项，报告 6.2 与 8.3 已如实标注，其结果不用于改动预注册结论。
- 风险筛选是启发式约束，不提供形式化安全保证。
- 算法对照只覆盖完整风险方法：`D_FIXED` 与 `D_DDQN_FIXED`。开题还要求基础方法上的 Double DQN 对照（A 的 Double DQN 版本），受 CPU 预算限制未训练，本包内没有对应的权重或逐回合记录；报告表8-1 已记为偏差，未用推算值替代。
- 同样没有的是「以动态筛选训练」的策略臂：动态阈值只作为同一 `D_FIXED` 冻结检查点上的测试期对照运行，因此不能据本包数据宣称动态筛选训练出的策略更好。
"""
    write_text(stage / "README_审计说明.md", readme)

    # Hash last so every delivered file, including this README, is registered.
    checksums = []
    for path in sorted(stage.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS.txt":
            checksums.append(f"{sha256(path)}  {path.relative_to(stage).as_posix()}")
    write_text(stage / "SHA256SUMS.txt", "\n".join(checksums) + "\n")


def zip_stage(stage: Path) -> Path:
    archive = AUDIT / f"{STAGE_NAME}_{datetime.now().strftime('%Y%m%d')}.zip"
    if archive.exists():
        archive.unlink()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as handle:
        for path in sorted(stage.rglob("*")):
            if path.is_file():
                handle.write(path, arcname=f"{stage.name}/{path.relative_to(stage).as_posix()}")
    return archive


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the audit bundle.")
    parser.add_argument("--commit", default=None)
    parser.add_argument("--base-commit", default=FROZEN_COMMIT)
    parser.add_argument("--skip-zip", action="store_true")
    args = parser.parse_args()
    commit = args.commit or git("rev-parse", "--short=12", "HEAD")
    AUDIT.mkdir(parents=True, exist_ok=True)
    stage = AUDIT / STAGE_NAME
    build(stage, commit, args.base_commit)
    print(f"built {stage}")
    if not args.skip_zip:
        archive = zip_stage(stage)
        print(f"wrote {archive} ({archive.stat().st_size / 1024 / 1024:.1f} MiB)")


if __name__ == "__main__":
    main()

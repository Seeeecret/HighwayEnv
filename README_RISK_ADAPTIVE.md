# 基于HighwayEnv的风险自适应强化学习驾驶决策与鲁棒性评测

本项目在HighwayEnv（1.12.2.dev0，GitHub main分支快照）上实现《开题报告》和《内容_整理版》中描述的完整方法链：多帧风险感知观测、参数化交通场景与事件、TTC风险奖励、多因子短时域风险预测、固定/动态动作筛选、掩码DQN/Double DQN、消融与鲁棒性实验、Q值与风险可视化。

原始HighwayEnv的环境、车辆动力学与渲染代码保持不变，所有项目代码集中在新增的`risk_adaptive/`包中；对上游仅做了一处可选依赖兼容补丁，保证在缺少C扩展`noise`时仍可`import highway_env`。

## 一、方法概览

每个决策时刻$t$：

1. 构造4帧堆叠的36维局部运动学观测$x_t=[o_{t-3},o_{t-2},o_{t-1},o_t]$，并附加5维动作掩码，共149维。
2. 对当前合法动作逐一推演自车2s轨迹，同时用匀速（CV）和匀加速（CA）模型预测周围车辆，计算TTC、前向间距、后向间距、横向冲突4类风险分量，加权得到$R(x,a)$。
3. 由局部密度$D(x)$和CV/CA分歧$U(x)$得到动态阈值$\tau(x)$，筛出安全动作集合$A_{\text{safe}}$；空集时回退到风险最小的动作。
4. 掩码DQN只在允许动作上做$\arg\max$，目标网络也只在下一状态的允许动作上取最大值；Double DQN由在线网络选动作、目标网络估值。
5. 执行动作后按$r_t=v_{\text{norm},t}-10c_t-\lambda_h h_t-\lambda_l l_t$计算奖励。
6. 在隔离的测试种子、参数区间、噪声水平与交通行为下评测碰撞率、危险接近率、筛选触发率、回退率、预测指标和决策时延。

## 二、目录结构

```text
risk_adaptive/
├── __init__.py           # OpenMP兼容设置与包导出
├── config.py             # 所有超参数、场景范围与A/B/C/D方法预设
├── env.py                # RiskAdaptiveEnv：场景注入、事件更新、观测/动作空间
├── obs.py                # 36维单帧 + 4帧堆叠 + 观测噪声
├── scenarios.py          # normal/brake/cutin/density场景与事件车辆
├── wrapper.py            # 动作筛选、掩码观测、TTC/换道奖励、风险info
├── replay.py             # 预分配经验回放池
├── agent.py              # Q网络、掩码DQN/Double DQN、ε-greedy
├── train.py              # 训练循环、验证、检查点与日志
├── evaluate.py           # 测试集回合评测与预测指标
├── metrics.py            # 汇总、Wilson区间、跨种子聚合、CSV输出
├── experiments.py        # 消融/阈值/算法/泛化/噪声五组实验
├── visualize.py          # 带注释的GIF、决策时间线与逐帧CSV
├── utils.py              # 车道槽位、TTC、Wilson区间、JSON工具
└── risk/
    ├── predictor.py      # CV/CA短时域预测与四类风险
    └── filter.py         # 固定/动态阈值筛选与回退

tests/test_risk_adaptive.py   # 15个单元/集成测试

scripts/                      # 本项目的实验与交付工具（该目录同时含上游自带的示例脚本与notebook）
├── train_controlled.py       # 5配置×5种子受控训练（固定100k步）
├── evaluate_controlled.py    # 七个阶段：main、filter、validation、sensitivity、noise、generalization、weights
├── build_prediction_validation.py  # 候选动作2s反事实标签
├── analyze_controlled.py     # 两级聚类bootstrap、配对差值、开题目标核对
├── analyze_prediction.py     # 预测指标的查准/查全/误报/漏报
├── make_controlled_figures.py
├── render_report_tables.py   # 从analysis.json回写报告表格
├── check_table_numbers.py    # 正文表格与analysis.json逐格比对
├── check_report.py           # 题注编号、图片路径、引用完整性
├── make_report_docx.py       # Markdown → docx
├── update_report_toc.py      # Word COM填充目录域并导出PDF
└── build_audit.py            # git快照 + 全部产物 + SHA256SUMS + zip

report/                       # 期末报告_v2.md（唯一来源）、期末报告.docx（交付件）、_qa/（体检与抽取材料）
audit/                        # 审计包zip（本地，不上传）
runs_controlled/              # 25次训练的权重与日志
results_controlled/           # 逐回合CSV、缓存、analysis、figures
results_prediction/           # 候选动作标签与预测指标
visualizations/               # 回放MP4/GIF、timeline.png、逐决策CSV
README_RISK_ADAPTIVE.md       # 本文档
```

`docs/`、`CODE_OF_CONDUCT.md`、`CONTRIBUTING.md`等属于上游仓库自带内容。开题与需求材料（`开题报告.docx`、`HighwayEnv自动驾驶决策功能扩展开题报告_修订版.docx`、`内容_整理版.docx`）保存在项目目录同级的`强化学习/`下，未纳入本仓库；报告正文逐条对照的开题全文抽取在`report/_qa/kaiti_source.txt`。

上游兼容性改动：

- `highway_env/road/generation/engine/agents.py`：将`noise`改为可选导入，缺失时使用纯Python实现。
- `highway_env/road/generation/engine/_perlin_fallback.py`：新增2D Perlin噪声回退实现，仅用于程序化道路生成。

## 三、安装与快速开始

已在Windows 10、Python 3.13.5（`D:\Anaconda\python.exe`）、PyTorch 2.14.0+cpu、Gymnasium 1.4.0、NumPy 2.1.3、pygame 2.6.1下验证。

```bash
cd "C:/Users/白浩然/Desktop/强化学习/期末项目"

# 以可编辑模式安装当前快照（已安装时可跳过）
python -m pip install -e .

# 自检
python -c "import highway_env, risk_adaptive; print(highway_env.__version__)"
python -m pytest tests/test_risk_adaptive.py -q
```

### 最终实验入口（报告数字的来源）

训练入口不接受命令行参数，固定跑`A/B/C/D_FIXED/D_DDQN_FIXED`×种子0–4共25次，已完成的run会自动跳过：

```bash
cd "C:/Users/白浩然/Desktop/强化学习/期末项目"
D:/Anaconda/python.exe scripts/train_controlled.py

# 一次性最终测试 + 同检查点筛选比较（默认阶段）
D:/Anaconda/python.exe scripts/evaluate_controlled.py --workers 10
# 验证块：阈值敏感性 / 噪声与行为泛化 / 后置补做的筛选与风险权重
D:/Anaconda/python.exe scripts/evaluate_controlled.py --only sensitivity --workers 4
D:/Anaconda/python.exe scripts/evaluate_controlled.py --only noise,generalization --workers 4
D:/Anaconda/python.exe scripts/evaluate_controlled.py --only filter,weights --workers 10
D:/Anaconda/python.exe scripts/evaluate_controlled.py --rebuild-only   # 从缓存重建CSV

# 统计、图、报告与审计包
D:/Anaconda/python.exe scripts/analyze_controlled.py
D:/Anaconda/python.exe scripts/make_controlled_figures.py
D:/Anaconda/python.exe scripts/check_table_numbers.py
D:/Anaconda/python.exe scripts/make_report_docx.py --source report/期末报告_v2.md --output report/期末报告.docx
D:/Anaconda/python.exe scripts/build_audit.py
```

完整的复现顺序（含依赖锁定与预测验证）见报告附录A。

### 早期链路冒烟训练（约1分钟）

下面这组命令走`risk_adaptive.train`/`experiments`，用于快速验证全链路，不是报告数字的来源。注意`--method D`是配置里的早期预设（风险奖励+动态筛选），受控实验并没有训练这个臂：

```bash
python -m risk_adaptive.train --method D --seed 0 --smoke
```

### 早期链路正式训练一组

```bash
python -m risk_adaptive.train --method D --seed 0 --steps 100000
```

结果写入`runs/D/seed_0/`：

```text
best.pt  last.pt  config.json  training_summary.json
train_log.csv  episodes.jsonl  validation.json
```

`best.pt`按验证集`(碰撞率, -平均回报)`字典序选择；未启用验证时保存最终权重。

### 早期链路评测一组模型

```bash
python -m risk_adaptive.evaluate \
  --model runs/D/seed_0/best.pt --method D \
  --split test --episodes 100 --out results/eval_D
```

输出`episodes.csv`与`summary.json`，包含总体及分场景指标。

### 早期链路五组主实验与敏感性分析

```bash
python -m risk_adaptive.experiments --stage all --seeds 0,1,2
```

`--stage all`包含消融、阈值、算法、泛化、噪声五组主实验；参数敏感性分析作为独立阶段运行，复用已训练的D组权重，不重新训练：

```bash
python -m risk_adaptive.experiments --stage sensitivity --seeds 0,1,2
```

快速验证全部实验链路：

```bash
python -m risk_adaptive.experiments --stages all,sensitivity --smoke --seeds 0 \
  --runs C:/tmp/ra_runs --results C:/tmp/ra_results
```

注意：旧版`experiments.py`保留用于早期探索，不是最终结果入口；最终受控实验由`scripts/train_controlled.py`与`scripts/evaluate_controlled.py`编排，固定100k步并在验证块上做敏感性/噪声/行为诊断。显式给定`--steps`（包括`--smoke`）时关闭验证以节省时间；不给定`--steps`时按预设步数训练并定期验证。

### 可视化

报告交付的两条回放都用最终测试块（`--split final`）与冻结检查点`runs_controlled/D_FIXED/seed_0/last.pt`重新生成：

```bash
# 图7-14：成功案例，cutin / seed 3102 / 高密度，200步无碰撞
D:/Anaconda/python.exe -m risk_adaptive.visualize \
  --model runs_controlled/D_FIXED/seed_0/last.pt --method D_FIXED \
  --scenario cutin --seed 3102 --split final --density high --out visualizations

# 图7-15：失败案例，density / seed 3181 / 高密度，90步碰撞
D:/Anaconda/python.exe -m risk_adaptive.visualize \
  --model runs_controlled/D_FIXED/seed_0/last.pt --method D_FIXED \
  --scenario density --seed 3181 --split final --density high --out visualizations
```

每条输出目录（`visualizations/D_FIXED_cutin_seed3102/`、`visualizations/D_FIXED_density_seed3181/`）包含：

- `policy.mp4`与`policy.gif`：环境画面叠加中文信息面板，含步数、动作、奖励、5个Q值、4类风险分量、阈值、D/U、实际TTC、允许/屏蔽动作、回退标记、速度，以及青色候选动作2 s预测轨迹和橙色已行驶历史轨迹。
- `timeline.png`：Q值曲线、所选动作风险与阈值曲线、允许/屏蔽动作条带及动作标记；报告中的图7-14、图7-15是它的副本。
- `decisions.csv`：逐决策完整记录，含每个候选动作的风险分量与被屏蔽原因。
- `summary.json`：回合摘要与文件路径，逐项对应`results_controlled/episodes.csv`的同一行。

注意`--method`必须写实际训练的方法名：受控实验只有`A`/`B`/`C`/`D_FIXED`/`D_DDQN_FIXED`五组，`runs_controlled/`下没有`D`，因为开题定义的完整方法D（风险奖励+动态筛选）在受控协议里没有训练（`runs/D/`是早期200k步协议的遗留run，不是报告数字的来源）。`visualizations/`下另有cutin seed 3100/3101与早期测试块的探索性渲染，其检查点或协议早于冻结运行、无法与`episodes.csv`逐行对上，因此既不写进报告也不进审计包。

## 四、公式与代码映射

| 文档中的定义 | 代码位置 | 说明 |
|---|---|---|
| $x_t=[o_{t-3},\dots,o_t]$ | `obs.py` | 4×36帧堆叠，重置时用首帧填充4份 |
| 观测噪声 | `obs.py:build_frame` | 相对位置、速度加高斯噪声后重算TTC；风险预测复用同一受扰状态 |
| 周车状态重建 | `risk/predictor.py:_snapshots` | 只读取当前帧槽位缓存，噪声下不访问干净真值 |
| $TTC_{ij}=d_{ij}/(v_i-v_j)$ | `utils.py:time_to_collision` | 仅$d>0$且$v_i>v_j$时有效，否则$+\infty$ |
| $R(x,a)=\sum_k w_kR_k$ | `risk/predictor.py:_weighted` | 默认权重0.4/0.2/0.2/0.2 |
| $A_{\text{legal}}$ | `env.action_type.get_available_actions()` | HighwayEnv的离散元动作 |
| $A_{\text{safe}}=\{a\in A_{\text{legal}}\mid R(x,a)\le\tau_0\}$ | `risk/filter.py:fixed_multi` | 固定多因子阈值 |
| 仅TTC固定阈值 | `risk/filter.py:fixed_ttc` | 使用分量0，$\tau=0.5$ |
| $\tau(x)=\mathrm{clip}(\tau_0-\alpha D-\beta U,\tau_{\min},\tau_{\max})$ | `risk/filter.py:dynamic_multi` | $\tau_0=0.45,\alpha=\beta=0.15,[0.15,0.80]$ |
| 空安全集回退 | `risk/filter.py` | 取$R$最小动作，同风险取动作编号最小 |
| 掩码观测 | `wrapper.py` | 最后5维为允许动作掩码 |
| 奖励$r_t$ | `wrapper.py:step` | $v/40-10c-\lambda_h h-\lambda_l l$，$\lambda_h=1,\lambda_l=0.05$ |
| 掩码DQN目标 | `agent.py:_compute_targets` | 下一状态允许动作上取最大 |
| Double DQN目标 | `agent.py:_compute_targets` | 在线网络选动作、目标网络估值 |
| 损失$L(\theta)$ | `agent.py:update` | MSE + Adam + 梯度裁剪 |
| Wilson区间 | `utils.py:wilson_interval` | 95%置信区间，$z=1.96$ |
| 跨种子聚合 | `metrics.py:aggregate_runs` | 均值、总体标准差、合并Wilson区间 |

### 终止与截断

经验回放同时保存`terminated`和`truncated`。计算目标时只用`terminated`抑制自举：

$$
y_t=r_t+\gamma(1-d_t)\max_{a'\in A(s_{t+1})}Q_{\theta^-}(s_{t+1},a')
$$

其中$d_t$为真实终止标记。达到40s时限的截断回合仍按$r_t+\gamma\max Q$自举，避免把“时间到”误当成“撞车”。

## 五、观测空间

单帧36维：

| 维度 | 内容 | 归一化 |
|---|---|---|
| 0 | 自车速度 | 除以`Vehicle.MAX_SPEED`（40m/s） |
| 1 | 自车车道序号 | 相对中间车道归一化到$[-1,1]$ |
| 2 | 自车横向偏移 | 除以半个车道宽，裁剪到$[-1,1]$ |
| 3–32 | 6个车道槽位×5个特征 | 见下 |
| 33–35 | 左/当前/右车道前方TTC风险 | $[0,1]$ |

6个槽位顺序为：左车道前/后、当前车道前/后、右车道前/后。每个槽位5个特征：

```text
[存在标志, dx/120, dy/12, dv_long/20, dv_lat/20]
```

`dx`为纵向距离（前方为正，范围$-60\sim120$m），`dy`为横向偏移（$|dy|\le6$m），`dv_long`/`dv_lat`为沿车道方向和法向的相对速度。每个槽位只保留最近的前车和最接近的后车。

观测噪声$n\in\{0,0.02,0.05,0.1\}$按以下标准差注入：

- 纵向距离：$100n$m；
- 横向偏移：$6n$m；
- 纵/横向相对速度：$20n$m/s。

例如$n=0.1$时纵向位置噪声标准差为10m。观测噪声使用独立随机流，同一重置种子下不改变场景生成与初始车流；噪声不改变真实状态与奖励，但DQN输入与风险筛选器读取同一份受扰观测：`build_frame`把加噪后的相对位置/速度写入`_obs_noise_cache`，`RiskPredictor._snapshots`据此重建周车状态，不会退回仿真器真值。CA所需的周车加速度由相邻两帧受扰速度差分得到（裁剪到$[-8,6]$m/s²），因此强噪声也会放大加速度估计误差，这一点会计入CV/CA分歧并反映在不确定性$U$中。

4帧堆叠后为144维，拼接5维掩码后观测空间为`Box(149,)`，范围$[-3,3]$。

## 六、场景与事件

环境固定为4车道、10000m直道，背景车流分布在自车起点附近700m范围内；仿真15Hz、策略5Hz、单回合40s；自车位于2号车道（索引1），初始25m/s，起点$s=100$m。

| 场景 | 生成方式 |
|---|---|
| `normal` | 随机背景车流，允许换道 |
| `brake` | 同车道前方生成一辆事件车，在触发时刻以参数化减速度急刹；背景交通禁用换道，事件车在触发前按IDM行驶 |
| `cutin` | 相邻车道生成一辆低速事件车，触发后禁用MOBIL并强制切入自车车道；背景交通禁用换道 |
| `density` | 高密度背景车流，密度固定为`high` |

训练/验证/测试使用互不重叠的种子区间与事件参数区间：

| 项目 | 训练 | 验证 | 测试 |
|---|---|---|---|
| 种子区间 | 0–999 | 1000–1999 | 3000–3999（实际使用3000–3199；旧块2000–2999停用） |
| 急刹前距/m | 24–40 | 20–36 | 8–14 |
| 急刹减速度/(m/s²) | 3.5–5.0 | 4.0–5.5 | 6.0–8.0 |
| 急刹触发/s | 2.0–4.0 | 2.0–4.0 | 1.5–3.0 |
| 切入前距/m | 8–16 | 6–14 | 3–6 |
| 切入速度差/(m/s) | 1–3 | 2–4 | 4–6 |
| 切入触发/s | 2.0–4.0 | 2.0–4.0 | 1.5–3.0 |
| 低/中/高密度车辆数（训练、验证） | 8/18/35 | 8/18/35 | — |
| 低/中/高密度车辆数（测试） | — | — | 5/24/55 |

测试区间刻意比训练更激进，用于检验分布偏移下的泛化，而不是随机划分同分布样本。

交通行为支持`default`、`aggressive`、`conservative`三种背景车参数，用于测试阶段的行为泛化。

## 七、风险预测与动作筛选

### 7.1 短时域预测

预测时域2s，步长0.25s，共8步。自车按候选元动作推演：

- `LANE_LEFT`/`LANE_RIGHT`：横向偏移±4m，1.5s内用平滑插值完成换道；
- `FASTER`：加速度+2m/s²；
- `SLOWER`：加速度−3m/s²；
- `IDLE`：匀速。

周围车辆分别按CV（恒定速度）和CA（使用由观测速度差分估计的加速度，裁剪到$[-8,6]$m/s²）预测，二者风险差用于不确定性$U$。

周车状态不是直接读取仿真器真值，而是从当前观测缓存重建：

- 只考虑本帧6个观测槽位中的车辆，与DQN看到的周车集合一致；
- 有观测噪声时，位置与相对速度直接复用`_obs_noise_cache`中的受扰值；
- CA加速度由连续两帧的受扰绝对速度差分估计，间隔异常时置0，不使用环境内部的`vehicle.action`；
- 仅当调用方尚未生成观测（例如单独调用预测器）时，才以真值为基础即时加噪，且不会把无噪值送入聚合。

### 7.2 四类风险分量

| 分量 | 计算 | 归一化 |
|---|---|---|
| $R_{\text{TTC}}$ | 同车道前方且自车更快时的TTC | $1-\min(TTC,2)/2$ |
| $R_{\text{gap}}$ | 期望间距$10+1.5v_{\text{ego}}$与实际前距之差 | 裁剪到$[0,1]$ |
| $R_{\text{rear}}$ | 后向期望间距$6+1.0v_{\text{ego}}$与后向TTC风险取最大 | 裁剪到$[0,1]$ |
| $R_{\text{conflict}}$ | 换道时横向净空$\lvert dy\rvert-2$，仅考虑$\lvert dx\rvert<8$m | 除以`conflict_distance=10` |

总风险$R=0.4R_{\text{TTC}}+0.2R_{\text{gap}}+0.2R_{\text{rear}}+0.2R_{\text{conflict}}$。

### 7.3 动态阈值

- 密度$D(x)=\min(1,N_{50}/12)$，$N_{50}$为观测槽位中位于自车50m内的车辆数；
- 不确定性$U(x)=\min(1,\overline{\lvert R_{\text{CV}}-R_{\text{CA}}\rvert}/0.25)$，对全部合法动作取平均；
- 动态阈值$\tau(x)=\mathrm{clip}(0.45-0.15D-0.15U,0.15,0.80)$。

筛选模式：

| 模式 | 评分 | 阈值 | 用途 |
|---|---|---|---|
| `none` | 不筛选 | — | A/B组 |
| `fixed_ttc` | $R_{\text{TTC}}$ | 0.5 | 阈值消融 |
| `fixed_multi` | $R$ | 0.45 | C/D_FIXED组与阈值消融 |
| `dynamic_multi` | $R$ | $\tau(x)$ | 同检查点动态对照与阈值消融 |

若安全集为空，选择风险最小的动作；风险相同则选动作编号最小者，并置`fallback=True`。

### 7.4 掩码与执行

掩码由当前风险报告生成，作为观测最后5维输入网络。闭环评测时智能体只在允许动作中采样，因此不会请求被屏蔽动作，`replacement_rate`恒为0；该指标主要用于外部策略或人工指定动作接入包装器时的统计。筛选对无掩码Q贪心提案的实际影响由`intervention_rate`统计。包装器仍保留保护逻辑：若外部请求的动作被屏蔽，则执行允许集合中风险最小者。

## 八、掩码DQN与Double DQN

### 8.1 网络与训练参数

| 参数 | 值 |
|---|---|
| 输入/输出 | 149维 → 5个动作Q值 |
| 隐藏层 | 128×128，ReLU |
| 折扣因子$\gamma$ | 0.99 |
| 学习率 | $5\times10^{-4}$ |
| 批大小 | 64 |
| 回放池 | 100000 |
| 训练起始步 | 1000 |
| 目标网络同步 | 每1000步 |
| 梯度裁剪 | 10 |
| ε起点→终点 | 1.0→0.05，占总步数前30% |
| 设备 | CPU（限制单线程） |

### 8.2 目标计算

令$m_{t+1}(a')=\mathbb{1}[a'\in A(s_{t+1})]$：

- DQN：

$$
y_t=r_t+\gamma(1-d_t)\max_{a'}\left[Q_{\theta^-}(s_{t+1},a')m_{t+1}(a')\right]
$$

- Double DQN：

$$
a^*=\arg\max_{a'}Q_\theta(s_{t+1},a')m_{t+1}(a'),\qquad
y_t=r_t+\gamma(1-d_t)Q_{\theta^-}(s_{t+1},a^*)
$$

若下一状态掩码全为0（理论上不会发生），回退为全部动作可选，避免目标恒为空。

### 8.3 动作选择

- 贪心：$\arg\max_{a\in A_{\text{allow}}}Q(s,a)$；
- 探索：以$\epsilon$概率在$A_{\text{allow}}$上均匀采样，否则贪心；
- 训练时掩码来自当前观测最后5维；评测时同样使用。

## 九、实验协议

### 9.1 受控主消融

最终主消融固定筛选类型为`fixed_multi`，只改变风险奖励与算法：

| 组别 | 风险奖励 | 测试期筛选 | 算法 |
|---|---|---|---|
| A | 否 | 无 | DQN |
| B | 是 | 无 | DQN |
| C | 否 | 多因子固定阈值 | DQN |
| D_FIXED | 是 | 多因子固定阈值 | DQN |
| D_DDQN_FIXED | 是 | 多因子固定阈值 | Double DQN |

动态筛选不再作为独立训练的“完整方法”，而是在同一`D_FIXED`检查点上作为测试期对照。这样C与D_FIXED只差风险奖励，D_FIXED与D_DDQN_FIXED只差自举目标。

### 9.2 同检查点筛选比较

在B检查点与D_FIXED检查点上各比较`none`、`fixed_ttc`、`fixed_multi`、`dynamic_multi`四态，共8个臂。同一行内奖励、权重、训练种子、预算与测试回合完全一致，用于回答“多因子是否优于单TTC”和“动态阈值是否优于固定阈值”。其中`D_FIXED`的`none`与`fixed_ttc`两臂、以及跨检查点的`D_FIXED|none − B|none`对照，是协议冻结、首轮分析完成之后补做的，复用同一批冻结检查点与同一批最终测试回合，不改动此前已报告的任何数字。

### 9.3 算法对比

D_FIXED与D_DDQN_FIXED配置完全相同，仅`double_dqn`不同；两者使用同一观测、掩码、奖励、训练预算与种子，用于比较DQN与Double DQN在当前协议下的安全指标。

开题还要求在基础方法上也比较DQN与Double DQN。该臂（A的Double DQN版本，即无风险奖励、无掩码）受CPU预算限制没有训练，因此本项目只能判断Double DQN在“已有风险奖励+固定多因子掩码”之上的稳定性收益，不能判断它在裸基础方法上的收益。这一偏差记在报告表8-1，未用推算或外部数字填补。

### 9.4 泛化实验

在验证块上固定B、C、D_FIXED，分别用`default`、`aggressive`、`conservative`三种背景交通行为评测；不触碰最终测试块。

### 9.5 噪声鲁棒性

B与D_FIXED在噪声$n\in\{0,0.02,0.05,0.1\}$下评测验证块的四类场景。DQN与风险筛选器使用同一份受扰周车观测；风险预测不额外读取无噪声真值。噪声只进入观测链路，不改变环境真实状态与奖励计算；碰撞与TTC指标仍按真值统计。该阶段没有动态筛选臂，因此不能据此判断动态阈值在噪声下是否更优。

### 9.6 参数敏感性

两个敏感性阶段都不重新训练网络，只在验证块1000–1999上改变评测期参数，结果不回写最终测试。

**阈值敏感性。** 固定B检查点与`fixed_multi`筛选，只改$\tau_0$：

| 变体 | 参数 |
|---|---|
| `B_tau0.25` / `B_tau0.35` / `B_tau0.45` / `B_tau0.55` / `B_tau0.65` | 固定多因素阈值$\tau_0=0.25$–$0.65$ |

**风险权重敏感性。** 固定D_FIXED检查点、`fixed_multi`筛选与$\tau_0=0.45$，只改四个风险分量[TTC, gap, rear, conflict]的权重。权重只进入评测期的风险分数与允许集，不改变策略权重、奖励定义或测试回合：

| 变体 | 权重[TTC, gap, rear, conflict] |
|---|---|
| 冻结（基线，复用验证块的干净`D_FIXED`行） | 0.4, 0.2, 0.2, 0.2 |
| `D_FIXED_w_equal` | 0.25, 0.25, 0.25, 0.25 |
| `D_FIXED_w_ttc_heavy` | 0.70, 0.10, 0.10, 0.10 |
| `D_FIXED_w_no_rear` | 0.50, 0.20, 0.00, 0.30 |

两个阶段每格都是5个训练种子×20回合×4场景=400回合，仍以训练种子为独立单位做两级聚类bootstrap。权重敏感性已在报告7.5与表7-17给出：三个方案的碰撞率点估计都低于冻结权重，但95%区间全部跨0；因为$\tau_0$是按冻结权重的分数尺度定的，换权重等于同时改变筛选严格程度，所以该实验只说明“当前功效分辨不出权重选择”，不能为冻结权重辩护也不能否定它。

### 9.7 训练与评测规模

| 项目 | 最终值 |
|---|---|
| 训练步数 | 100000（CPU预算下的固定预算） |
| 训练种子 | 0,1,2,3,4 |
| 独立训练配置 | 5组（A/B/C/D_FIXED/D_DDQN_FIXED），共25次训练 |
| 验证回合 | 每模型种子每场景20（共80） |
| 最终测试回合 | 每场景50，四场景共200/模型种子 |
| 每方法总回合 | 5种子×200=1000 |
| 测试密度 | `density`场景固定高密度；其余场景低/中/高循环 |
| 噪声水平 | 0/0.02/0.05/0.1（仅B与D_FIXED，σ=0复用验证块干净行） |
| 筛选比较 | 2个检查点×4种筛选态=8臂，各5种子×200回合 |
| 风险权重方案 | 冻结基线+3个变体，验证块各400回合 |
| 逐回合记录 | 22600行（main 5000、filter 8000、validation 1600、sensitivity 2000、noise 2400、generalization 2400、weights 1200） |
| 候选动作记录 | 160个反事实回合共76796行，独立预测种子4000–4031 |
| 统计单位 | 训练种子；种子→回合两级聚类bootstrap |

最终测试块3000–3999中实际使用3000–3199，协议冻结后只评测一次；验证块1000–1999用于阈值、风险权重、噪声与行为诊断；旧测试块2000–2999停用。所有方法统一加载100k步的`last.pt`，不使用验证集挑选检查点。`--smoke`将种子截为1个、每场景回合数截为3、训练步数设为2000、验证回合设为2，噪声水平降为0/0.05。

上表里有三项是协议冻结、首轮分析完成之后补做的，用`stage`列与预注册结果区分，复用同一批冻结检查点、同一批最终测试回合与同一套指标定义，不用于选择模型、阈值或方法，也不改动此前已报告的任何一个数字：`filter`阶段的`D_FIXED|none`与`D_FIXED|fixed_ttc`两臂（对应开题“完整模型关闭筛选再测”与“单一TTC相对多因素的增量增益”）、以及`weights`阶段的风险权重敏感性。基础方法A的Double DQN版本未训练，因此算法对比只覆盖完整风险方法，该偏差已写入报告表8-1。完整任务清单见审计包`results/jobs.json`。

## 十、指标定义

| 指标 | 定义 |
|---|---|
| `collision_rate` | 发生碰撞的回合数/总回合数，附Wilson 95%区间 |
| `dangerous_rate` | 回合内最小实际TTC<2s的回合比例 |
| `avg_speed` | 回合平均速度 |
| `avg_distance` | 回合平均行驶距离（速度对策略步长积分） |
| `avg_return` | 回合累计训练奖励（含风险塑形，仅用于训练诊断） |
| `avg_base_return` | 回合累计基础奖励$v_{\text{norm}}-10\cdot\text{collision}$，跨组统一口径 |
| `lane_changes_per_episode` | 回合平均换道次数 |
| `screening_rate` | 至少屏蔽一个动作的决策数/总决策数（筛选激活率） |
| `intervention_rate` | 无掩码Q贪心提案被屏蔽、实际动作被改动的决策数/总决策数 |
| `blocked_action_k_rate` | 第$k$个动作被屏蔽的决策数/总决策数，$k$为动作编号 |
| `fallback_rate` | 安全集为空而回退的决策数/总决策数 |
| `replacement_rate` | 外部请求动作被替换的决策数/总决策数（闭环智能体为0） |
| `decision_latency_ms` | Q网络前向+风险预测+筛选+动作解析的平均耗时，不含环境步进 |
| `policy_forward_ms` | Q网络前向与动作选择平均耗时 |
| `risk_compute_ms` | 风险预测+筛选+动作解析平均耗时 |
| `prediction_precision` | TTC预警的查准率 |
| `prediction_recall` | TTC预警的查全率 |
| `prediction_false_positive_rate` | 误报率 |
| `prediction_false_negative_rate` | 漏报率 |
| `avg_min_ttc` | 回合内最小实际TTC的平均值（仅统计有限值） |

预测指标的口径：在决策$t$，若所选动作的TTC风险分量>0则视为发出预警；若未来2s（10个策略步）内实际最小TTC<2s则视为真实危险。该指标评估短时域TTC预警，不等同于对“急刹/切入事件是否发生”的分类。

跨种子聚合输出均值、总体标准差，并把同组所有回合合并后重新计算Wilson区间；不把种子均值当作独立样本。

最终受控实验的相对变化写在`results_controlled/analysis/analysis.json`里：`main_relative`给出各方法相对基线A的碰撞率、危险接近率与速度相对变化；`contrasts`给出主消融的配对差值（B−A、C−A、D_FIXED−B、D_FIXED−C、D_DDQN_FIXED−A、D_DDQN_FIXED−D_FIXED）；`filter_contrasts`给出同一检查点内的筛选配对差值（如`B|fixed_multi−B|none`、`D_FIXED|fixed_multi−D_FIXED|none`）以及跨检查点的`D_FIXED|none−B|none`；`targets`把开题的预期目标与实测值并列。每个配对差值附95%区间和“差值为正的种子数/5”，不做显著性检验。

早期探索链路的每个阶段另出`comparisons.csv`，对碰撞率、平均速度、干预率和筛选激活率给出相对基线的绝对变化、相对变化及候选组Wilson区间。消融以A为基线，阈值以`TTC_FIXED`为基线，算法以`D_DQN`为基线，泛化以`default`行为为基线，噪声以无噪声为基线，敏感性以默认参数为基线。基线为0时相对变化记为0。

## 十一、输出目录

最终受控实验的输出（报告数字的来源）：

```text
runs_controlled/
└── <METHOD>/seed_<n>/
    ├── best.pt  last.pt          # last.pt 是评测统一加载的检查点
    ├── config.json               # 训练预设原样记录（早期模板仍写200000，实际由 --steps 100000 覆盖）
    ├── training_summary.json  train_log.csv  episodes.jsonl  validation.json
    └── lineage.json              # 代码commit与配置哈希

results_controlled/
├── jobs.json                     # 全部评测任务清单（含后置补做项）
├── episodes.csv                  # 22600行逐回合记录，按 stage/label 分列
├── summary_by_seed.csv
├── raw/<stage>__<label>__s<seed>__<split>__n<noise>__<behavior>__ep<n>__<filter>__tau<tau0>.json   # 按模型mtime缓存
├── analysis/analysis.json  analysis.md
└── figures/*.png                 # 报告插图；replay_*.png 是两条回放的 timeline.png 副本

results_prediction/
├── candidate_labels.csv          # 76796个合法候选动作的2 s反事实标签
├── raw/  analysis/  figures/

visualizations/<METHOD>_<SCENARIO>_seed<SEED>/
├── policy.mp4  policy.gif  timeline.png  decisions.csv  summary.json
```

早期探索链路（不是报告数字的来源）仍保留以下目录：

```text
runs/
└── <METHOD>/seed_<n>/
    ├── best.pt  last.pt
    ├── config.json
    ├── training_summary.json
    ├── train_log.csv
    ├── episodes.jsonl
    └── validation.json

results/
├── ablation/     episodes.csv summary.csv aggregate.csv aggregate.json comparisons.csv bars.png
├── threshold/    同上
├── algorithm/    同上
├── generalization/ episodes.csv summary.csv aggregate.csv aggregate.json comparisons.csv bars.png
├── noise/        episodes.csv summary.csv aggregate.csv aggregate.json comparisons.csv noise.png
├── sensitivity/  episodes.csv summary.csv aggregate.csv aggregate.json comparisons.csv sensitivity.png
├── training_curves/<RUN>.png
├── training_summary.csv
└── experiment_summary.json

visualizations/
└── <METHOD>_<SCENARIO>_seed<SEED>/
    ├── policy.gif
    ├── timeline.png
    ├── decisions.csv
    └── summary.json
```

`summary.csv`保留每个run、每个种子的整体与分场景记录；`aggregate.csv`给出跨种子均值、标准差、合并Wilson区间与总回合数；`comparisons.csv`给出相对基线的变化；`training_curves/<RUN>.png`绘制跨种子均值±标准差的TD损失与回合回报曲线，`training_summary.csv`汇总训练耗时、最终损失和验证指标。

## 十二、测试

```bash
python -m pytest tests/test_risk_adaptive.py -q
```

15个测试覆盖：

- A/B/C/D与阈值/算法预设配置；
- TTC公式与Wilson区间；
- 观测维度、归一化、噪声；
- 风险预测复用受扰观测且不读取更干净的真值；
- 4帧堆叠与重置填充；
- 固定/动态/TTC筛选、空集回退、关闭筛选；
- 掩码DQN目标与终止/截断处理；
- Double DQN目标选择；
- 训练/测试种子与事件参数隔离、切入触发；
- 奖励组成与掩码拼接；
- 30步训练冒烟。

## 十三、运行开销

在CPU（PyTorch CPU版，单线程）上实测：10个训练进程并行时每个进程约20–25步/秒，100k步单组训练约70–100分钟（含验证）。正式实验为5个唯一配置×5个种子=25次训练，累计约34.9 CPU小时（10进程并行时约4.5小时墙钟）。评测阶段单回合约6–8秒；主实验每场景50回合、验证实验每场景20回合；主实验10进程、验证/噪声/泛化各4进程，全部阶段约3.5–4小时墙钟。建议：

1. 先用`--smoke`验证全链路；
2. 分阶段运行：`scripts/evaluate_controlled.py --only validation|sensitivity|noise,generalization|filter,weights`；
3. 评测脚本按模型mtime缓存逐回合结果，重复启动会跳过已完成任务；用`--rebuild-only`从缓存重建CSV；
4. 固定使用100k步的`last.pt`，不用验证集挑选检查点；`best.pt`仅用于诊断；
5. 同检查点筛选比较复用B/D_FIXED权重，不增加训练成本。

## 十四、方法边界

- 风险预测器是基于运动学的短时域近似，不是学习型轨迹预测器；CV/CA分歧只作为不确定性代理。
- 风险预测只使用策略可获得的6槽位观测；观测噪声会同时进入DQN与筛选器，CA加速度由含噪速度差分估计，强噪声下$U$本身会变大，不能视为无偏的预测误差估计。
- 实验完全在HighwayEnv仿真中完成，结论不应直接外推到真实道路。
- 动作空间为5个高速元动作，横向控制被抽象为换道，未建模连续转向与动力学约束。
- 测试参数区间、噪声与交通行为是人为设定的分布偏移，用于相对比较，不代表真实世界分布。
- `screening_rate`衡量“筛选器是否激活”，`intervention_rate`衡量无掩码贪心提案是否被屏蔽改动；闭环掩码智能体不会请求被屏蔽动作，因此`replacement_rate`（外部请求替换）为0，但`intervention_rate`仍可反映筛选对Q贪心决策的影响。
- 动态筛选代码完整实现并作为测试期对照运行，但没有“以动态筛选训练”的独立策略臂；开题定义的完整方法D（风险奖励+动态筛选）没有单独训练，受控实验训练的是`D_FIXED`。因此“动态阈值是否优于固定阈值”只能在同一冻结检查点上比较测试期切换，不能推广为“用动态筛选训练出的策略更好”。
- 开题要求基础方法与完整风险方法下各比较DQN与Double DQN；本项目的算法对比只覆盖完整风险方法（`D_FIXED`与`D_DDQN_FIXED`），`A`的Double DQN版本受CPU预算限制未训练。该偏差记在报告表8-1，没有用推算值填补。
- 5个训练种子足以报告种子间变异，但在每组1000回合的规模下分辨不出0.02量级的碰撞率差异；报告对配对差值一律给出95%区间与“差值为正的种子数/5”，不做显著性检验。

## 十五、交付物对应关系

| 文档要求 | 本项目交付 |
|---|---|
| 多帧观测与场景改造 | `obs.py`、`env.py`、`scenarios.py` |
| TTC风险奖励与风险预测 | `wrapper.py`、`risk/predictor.py` |
| 固定/动态动作筛选 | `risk/filter.py`、`wrapper.py` |
| 掩码DQN/Double DQN | `agent.py`、`replay.py` |
| 受控训练与检查点 | `scripts/train_controlled.py`、`runs_controlled/<方法>/seed_<s>/`（`last.pt`为评测加载项） |
| 主消融、同检查点筛选、算法、泛化、噪声、阈值与风险权重 | `scripts/evaluate_controlled.py`、`results_controlled/episodes.csv`（按`stage`分列） |
| 聚类统计、置信区间与相对变化 | `scripts/analyze_controlled.py`、`results_controlled/analysis.json`、`comparisons.csv` |
| 独立候选动作预测验证 | `scripts/build_prediction_validation.py`、`scripts/analyze_prediction.py`、`results_prediction/candidate_labels.csv` |
| 训练曲线与训练耗时汇总 | `results_controlled/weights/<方法>/seed_<s>/train_log.csv`、`SEEDS.csv` |
| 图与报告 | `scripts/make_controlled_figures.py`、`results_controlled/figures/`、`report/期末报告_v2.md`、`scripts/make_report_docx.py` |
| Q值/风险/轨迹可视化 | `risk_adaptive/visualize.py`、`visualizations/`（报告图7-14、图7-15对应两条回放） |
| 可复现配置与测试 | `config.py`、`tests/test_risk_adaptive.py` |
| 可审计交付 | `scripts/build_audit.py`、`audit/风险自适应驾驶决策_审计包_*.zip`（git快照+补丁+全部CSV/图/视频+`SHA256SUMS.txt`） |

上表以`scripts/train_controlled.py`与`scripts/evaluate_controlled.py`为最终入口。旧版`risk_adaptive/experiments.py`、`runs/`与`results/`属于早期探索，其输出不是报告数字的来源，保留只为便于对照历史。

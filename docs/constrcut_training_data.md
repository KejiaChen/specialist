# 从 Vicon 合格试次构建 Diffusion Policy 训练数据

单机 X3 右手演示先按法兰参考轨迹验收，再从通过的窗口导出 FR3 基座系下的指尖 TCP 七维训练动作。IK 和 RCS 共用 **0.25 倍速、30 Hz** 的目标轨迹。每个 trial 最多保留一段连续轨迹，允许裁掉首尾连续失败的部分。中间出现一次 IK 失败或 RCS 裁剪，整条 trial 进入复核，训练窗口数为零。[后处理脚本](../scripts/construct_training_data.sh)

## 使用方法

先完成重建与 Vicon 评分。在 `specialist/` 项目根目录运行以下命令。脚本使用同级 `specialist_sim/` 的仿真环境、Omega 限速求解器，以及本机 RCS 环境，全程离线。RRD 读取器会临时监听本机回环地址。[上游工作流](workflow.md) · [重建与 Vicon 评分](reconstruct_and_compare_with_vicon.md)

```bash
bash scripts/construct_training_data.sh \
  --dataset datasets/pick_and_place_261125 --trials 049
```

同一批次可选多个试次。省略 `--trials` 时，处理累计评分表中全部 `stage=holdout && status=pass` 的试次。

```bash
bash scripts/construct_training_data.sh \
  --dataset datasets/pick_and_place_261125 --trials {049..055}

bash scripts/construct_training_data.sh --help
```

## 输入与参数

本任务的对齐轨迹统一保存在 `datasets/pick_and_place_261125/single/alignment/<批次名>/`。每个批次包含对齐后的 `estimate`、`state` RRD 和记录其路径的 `summary.csv`。现有批次为 `world_048_anchor01`。在 `specialist/` 中运行 `.venv/bin/python scripts/utils/align_world_048.py --name <新批次名>` 可生成新的 048 参考系对齐批次。训练验收通过 `--alignment-summary` 读取相应批次的清单。

输入是任务目录 `single/reconstruction/` 下的累计 `summary.csv`、`reconstruction.csv`、评分运行清单，以及清单中 `state_rrd` 指向的实际文件。脚本核对试次号、标定试次、评分、state 路径和时间窗。只有重建、未重新评分的新版 state 应先核对版本；若 state 晚于匹配的评分运行，脚本报告输入错误。显式选入 048 时会记录为 `skipped`，因为本批用 048 拟合 Vicon 标定参数。

| 参数 | 说明 |
|---|---|
| `--dataset PATH` | 必填，含 `single/` 的任务根目录。 |
| `--trials NNN [NNN ...]` | 选择一个或多个试次，支持 Bash 范围。 |
| `--scoring-run PATH` | 指定评分运行目录。默认从 `reconstruction/run_*/` 和 `reconstruction/history/run_*/` 中，按试次寻找最近且匹配的评分记录。 |
| `--alignment-summary PATH` | 使用对齐清单的 `state_rrd` 生成动作。脚本仍按原始 state 匹配 Vicon 评分，并在每条输入记录中保存原始及对齐后的路径。 |
| `--jobs N` | 同时验收的 trial 数，默认为 1。 |
| `--layout PATH` | FR3 的基座、夹爪安装和场景布局。默认用 `specialist_sim/src/specialist_sim/configs/fr3_omega.toml`。使用对应场地的标定配置。 |
| `--output-dir PATH` | 每次新建 `run_*/` 的父目录。默认 `specialist_sim/local/training/<任务名>/`。 |
| `--obs-steps N`、`--pred-steps N` | 每个窗口的观测历史、预测动作数，默认分别为 2 和 16。 |

RCS 默认从 `~/franka_control` 导入部署配置，解释器为 `~/miniforge3/envs/rcs/bin/python`。在其他机器上可用环境变量 `FRANKA`、`RCS_PY` 指定对应路径。仿真使用 `specialist_sim/.venv`、`specialist_sim/local/Omega-Infra-dev-fr3` 和 `local/fr3-env/solver`。

## 处理步骤

| 步骤 | 处理方式 | 产物或判据 |
|---|---|---|
| 1. 选择输入 | 只选 Vicon 独立验证通过的试次，关联同次评分的最新训练 state。 | 记录评分运行、时间窗、state 路径和 SHA-256。 |
| 2. 生成部署参考 | 将世界系演示 tag 转为 FR3 基座系目标法兰。先换控制点，再对位置线性插值、旋转做 SLERP。 | 每个部署 tick 为 1/30 秒，沿原视频前进 1/120 秒，末步落在原终点。 |
| 3. 生成法兰验收动作 | 动作 `k` 从 tick `k` 走到 `k+1`。平移是基座系位置差，旋转是左乘旋转向量，末列取到达时刻的绝对归一化夹爪开度。 | 从首帧累计并逐步核对位置、姿态和夹爪。按 30 Hz 消费已降速的动作。 |
| 4. 检查 IK | 用 Omega 限速 IK 保持首目标 30 tick，再给运动段计分。要求位置误差 ≤ **10 mm**、姿态误差 ≤ **6°**、求解收敛、无保持旧解、无关节超速。允许 Specialist 本体（含夹指）接触环境。FR3 与环境、FR3 与 Specialist 以及 FR3 自碰撞均使该帧失败。 | 允许移除连续失败的首尾位姿。两个合格位姿之间一旦有失败，整条待复核。 |
| 5. 检查 RCS | 从 IK 保留区间的首目标开始累计，用部署端 `CONFIGURED_ORIGIN` 的动作限幅器逐步比较输出和目标。 | 保留区间必须在 **5 mm / 3° 每步**限幅下零裁剪。仅首尾触发时，裁去连续失败动作后从新起点重新验收；中间触发就整条待复核。 |
| 6. 导出窗口 | 观测取动作起始时刻的法兰、开度及该时刻之前最近的图像（含同时刻）；预测动作取随后连续的步。 | 观测与预测均在同一保留区间内。同一任务的同一 trial 固定分入训练集或验证集，约 10% 的 trial 用于验证。 |

例如，动作 0–2 失败、3–100 全部通过、最后两步失败，可以保留 3–100。若第 50 步也失败，这个 trial 的窗口数为零。连续性要求针对原轨迹；在已验收轨迹上仍会按指定长度滑动取训练窗口。这里的两个误差量也各有含义：IK 衡量同一时刻模拟 tag 与演示目标的误差，RCS 衡量每步命令能否按部署约束发送。

## 输出与重跑

命令启动时会打印本次运行目录。先看其中的 `summary.csv`。每行对应一个 trial，含状态、原因、保留动作范围和窗口数。动作索引从 0 开始，`[start, stop)` 包含 `start`、不含 `stop`。用 `actions[start:stop]` 取 RCS 验收用的法兰动作，两端的绝对位姿分别是 `reference[start]` 和 `reference[stop]`。

| 路径（相对于本次运行目录） | 内容 |
|---|---|
| `summary.csv`、`layout_snapshot.toml` | 本批试次结果和本次使用的布局。 |
| `trial_NNN/input.json`、`processing.log` | 输入来源、评分与 state 哈希，以及处理过程日志。 |
| `trial_NNN/reference.npz` | 全程绝对法兰位姿 `xyz` / `xyzw`、夹爪开度 `width`、部署时间 `replay_t`、源时间 `source_t`，以及该手图像索引 `image_row`、图像时间 `image_t`。图像保留在原 state。 |
| `trial_NNN/actions.txt` | 离线验收用的全程法兰参考动作，列顺序为 `dx dy dz rx ry rz width`，单位分别为 m、rad 和 0–1 归一化开度。文件头记录原始起点。训练时使用下节导出的指尖 TCP 标签。 |
| `trial_NNN/ik_start.csv`、`ik_frames.csv`、`ik_summary.json` | 就位过程、运动段逐帧结果、IK 配置与超差区间。用 `source_s` 定位原视频中的抓取或释放动作。 |
| `trial_NNN/rcs_checks.json` | 每一轮 RCS 验收的动作范围、触发裁剪的原始动作索引、最大平移和转角。IK 已判为中间失败时，该文件为空列表。 |
| `trial_NNN/windows.csv`、`training_summary.json` | 训练窗口索引及试次验收结果。`kept_actions` 为连续保留范围，`source_s` 为对应的原视频时间范围。 |

`accepted` 表示有可用训练窗口；`review` 表示整条待复核或长度不足，窗口表仅含表头；`skipped` 表示该试次未满足 Vicon 入选条件；`error` 表示输入或执行出错。出现 `error` 时脚本继续处理本批其他试次，最后返回非零退出码。修正输入后用 `--trials` 重跑相应试次，每次生成独立运行目录。


## 导出 DECO 指尖 TCP 训练集

正式训练数据使用 `base_delta`。在工作区根目录运行下列命令，其中 `ACCEPTANCE_RUN` 指向验收目录，`OUTPUT_DIR` 指向新输出目录。

```bash
specialist/.venv/bin/python DECO/scripts/export_fr3_datasets.py \
  "$ACCEPTANCE_RUN" "$OUTPUT_DIR" \
  --deployment-config ~/franka_control/franka_umi/config/deployment.yaml
```

训练读取 `<新输出目录>/base_delta`，配置为 `DECO/config/fr3_base_delta.yaml`。验收目录中的 `actions.txt` 和 `reference.npz` 用于法兰回放与限幅检查。导出器从部署 YAML 读取 `hardware.flange_to_tcp`（平移米、四元数 xyzw），对每个法兰目标右乘该标定，再计算相邻指尖目标在 FR3 基座系中的平移差、左乘旋转增量和到达时刻的夹爪开度。每个窗口的完整标签位于 `action.chunk[16,7]`，`action[7]` 为第一步。

双帧观测取同条轨迹中的两个相邻部署 tick。每张源图像配其采集时刻插值得到的重建指尖位姿与夹爪开度。若首张图早于重建状态起点，导出器会略过无法配对的窗口。Parquet 中 `capture_time_s` 和 `source_target_time_s` 分别记录图像采集时刻和动作起点在原示教时间轴上的时刻。`meta/info.json` 保存实际使用的标定与控制点，`meta/episodes.jsonl` 保存划分和窗口数。

0.25 倍速双帧对照实验使用同一份 Parquet、视频和训练集归一化统计，配置为 `DECO/config/fr3_base_delta_capture.yaml`。读取器以当前动作行的 `capture_time_s` 为锚，在本条轨迹的不同曝光中选择最接近早 1/30 秒的历史帧，接受间隔为半个到一个半相机周期。两张图各取自身采集时刻的状态，缺少合格历史的窗口跳过。16 步标签仍从当前回放 tick 开始，动作按 30 Hz 执行，沿原示教以 0.25 倍速前进。相邻动作窗口可能复用同一对曝光。离线评估可调用 `LeRobotV21Dataset.locate_pair(index)` 获取轨迹、历史行和当前行，再从当前行取标签。

## 原速训练与四子步 IK 验收

在工作区根目录运行：

```bash
bash specialist/scripts/construct_training_data.sh \
  --dataset specialist/datasets/pick_and_place_261125 \
  --alignment-summary specialist/datasets/pick_and_place_261125/single/alignment/world_048_anchor01/summary.csv \
  --output-dir specialist_sim/local/training/pick_and_place_261125/world_048_original_ik \
  --original-speed-ik-only --ik-substeps 4 --jobs 8
```

原速数据集保存在 `datasets/pick_and_place_261125/single/alignment/deco_world048_original_ik/base_delta`（相对于 `specialist/`），DECO 配置用 `config/fr3_base_delta_original.yaml`。重新导出时，将打印的运行目录作为 `ACCEPTANCE_RUN`，在同一 `single/alignment/` 下选择新的批次目录。两帧观测对应相邻的原始相机曝光，每帧使用该时刻重建的指尖 TCP 和开度。第一个动作从当前曝光走到下一次曝光，16 步均为原速指尖 `base_delta`。Parquet 的 `source_image_row` 是原始图像行号，`capture_time_s` 是真实采集时间。视频和 Parquet 的容器时间戳按名义 30 Hz 编号。按 trial 划分训练和验证，使用新训练集的统计量。

IK 使用每个完整指尖动作的四个 30 Hz 执行子步。指尖平移做线性插值，姿态做 SLERP；每个子步换回法兰目标后求解并检查碰撞和关节速度。保留区间按完整曝光端点向内取整。每个窗口的历史、动作起点和 16 个未来端点全部位于通过区间内；RCS 不参与筛选。部署约定为保留上一次决策图像，每次新决策执行一个完整原速动作。该约定与现场执行器实现需分别核对。

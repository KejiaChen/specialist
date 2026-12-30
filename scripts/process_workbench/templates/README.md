# Specialist 训练母集

在线母集请使用逐帧 TCP 命令，将传感器目录与视频、逐帧数据一起导出。其他训练窗口命令只适用于离线母集。在线视觉开度无效时保留位姿，使用前请检查 visual_opening_valid。

<!-- TACTILE_GUIDE -->

可给导出命令加 `--vicon-filter accepted`，保留高精度和可用试次。也可选 `high`、`usable`、`review` 单独导出对应等级。默认 `all` 保留所有试次，含未评级。指定等级时，未评级试次会被排除，训练和验证沿用母集划分。

`config/episodes.jsonl` 中的 `vicon_grade` 按试次保存。拟合尺度在 0.95 至 1.05 且 P90 ≤ 15 mm 为高精度。其余已评级试次中，尺度在 0.90 至 1.10 且 P90 ≤ 20 mm 为可用，其余需复核。边界均包含在内。`config/info.json` 中的 `mother_vicon_filter` 记录母集导出时的筛选条件。

保留整个目录。原始视频和轨迹可能与上一版共享硬链接，只读使用。请在 Linux 独立 Python 环境中，从母集根目录安装依赖。

推荐使用 CPython 3.10。

```bash
sha256sum -c SHA256SUMS --quiet
python -m pip install -r tools/requirements.txt
```

在线母集按逐帧 TCP 导出。

```bash
python tools/export.py --preset 'DECO · 逐帧 TCP' --output ../deco_frames
```

离线母集还可使用下列窗口导出命令。

```bash
python tools/export.py --config example.yaml --output ../rgb130
python tools/export.py --config example.yaml --fov-deg 120 --output-size 448 448 --fps 15 --chunk-size 25 --output ../rgb120_h25
```

- 可重复指定 `--config` 组合导出。默认值由 YAML 覆盖，显式命令行参数优先。目标目录须在母集外且不存在。每份结果包含 `dataset.yaml`、`meta/`、视频、Parquet 和 `deco.yaml`。
- `image.fov_deg` 默认 130° 水平全角。按后镜头 Mei 主点偏移裁剪，X 向右，Y 向下，按输入宽高归一化。裁剪框必须在原图内。直接缩放到 `image.output_size`（宽、高，正偶数，默认 224×224）。每段实际裁剪框见 `meta/episodes.jsonl`。
- 如果裁剪框超出鱼眼有效圆，预览会显示受影响的试次数和全部相机的无黑角上限。Workbench 导出时可选择接受黑角、更换 HFOV 或取消。终端输入 y 接受，输入角度重新检查，直接回车取消。无人值守时只在明确接受本批所有黑角时加 `--allow-black-corners`。确认不会放宽原图边界或标定校验。
- 最终的 `dataset.yaml` 和 checkpoint 用 `image.allow_black_corners` 记录本次选择，每段的 `crop.black_corners` 表示实际裁剪结果。再次导出时会根据当前相机重新询问，载入旧选择不会自动接受。
- 训练视频和 DECO 输入共用 `image.output_size`。新配置只填这一处。生成的 `deco.yaml` 按 DECO 的高、宽顺序自动填写。旧 YAML 的 `deco.input_size` 会被忽略。对于 360 等非 32 倍数的尺寸，请使用支持这些尺寸的新版 DECO DP 编码器。
- OpenPI 的模型输入固定为 224×224，若自行导出其他尺寸，模型前处理仍会缩放。
- 窗口模式支持 30、15、10、5 Hz。H50 30 Hz 和 H25 15 Hz 覆盖相同时长。视频保留全部 30 Hz 帧，读取器通过 video_frame_index 对齐。逐帧 TCP 模式沿用 30 Hz 和原有观测与动作约束。
- `--state` 支持 none 或以逗号分隔的 ee_relative、ee_pose、joint_position、opening。YAML 使用 none 或有序列表。动作支持 ee_relative、tool_delta、base_delta、joint_absolute、joint_velocity。基座增量要求真实基座标定。
- 关节模式另需安装 mujoco 或指定环境变量 SPECIALIST_IK_PYTHON。使用 `--calibration` 指定 FR3 JSON，`--measured` 指定同一试次的实测 NPZ 目录。实测需真实基座标定。连续 IK 可用工具内的首帧虚拟放置。YAML 中 fr3.calibration 和 fr3.measured 相对 YAML 解析。
- OpenPI 使用 pi05_specialist_workbench_lora，将 OPENPI_SPECIALIST_DATASET 指向导出目录。DECO 使用导出时生成的 deco.yaml，移动后需更新 data.cache_dir。tools/readers 附匹配的读取器。不同训练集分别计算归一化统计。

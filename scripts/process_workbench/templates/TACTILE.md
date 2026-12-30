# Xense 触觉特征图解与使用指南

[返回母集 README](README.md) · [生成特征](#generate) · [读取训练样本](#read) · [帧对齐与校验](#alignment) · [直接调用 SDK](#sdk)

## 按问题选表征

表中名称可以直接传给 `--features` 和 `TactileReader`。点击名称查看单帧形状、SDK 输出和实采示例。

| 想了解什么 | 从这里开始 | 相关表征 |
| --- | --- | --- |
| 接触在哪里，压入多深 | [depth](#depth) | [coarse_depth](#coarse_depth) · [fine_depth](#fine_depth) |
| 整根手指承受了多大的力和力矩 | [wrench](#wrench) | [force_map](#force_map) · [force_norm](#force_norm) |
| 表面往哪个方向移动 | [flow](#flow) | [marker_2d](#marker_2d) · [marker_displacement](#marker_displacement) |
| 表面在三维空间里如何形变 | [mesh_3d](#mesh_3d) | [mesh_flow](#mesh_flow) · [mesh_norm](#mesh_norm) |
| 校正后的触觉图与空载时有何差异 | [rectify](#rectify) | [difference](#difference) · [aug_difference](#aug_difference) |
| 如何分别观察纹理和标记点 | [img_float](#img_float) | [marker_free](#marker_free) · [marker_enhance](#marker_enhance) · [object_enhance](#object_enhance) |

**如何读图**　示例固定取自 GSPS01 双指实采试次 `003`，由 Xense SDK 2.4.1 解算。除双指力曲线外，均展示 `0014`。接触前取第 361 帧（1.997 秒），夹持时取第 898 帧（6.473 秒），时间从首张 X3 画面算起。这些静态图随指南一起打包，当前母集可以使用其他试次编号。

**如何读数组**　以下尺寸均为默认配置下的单指单帧，顺序为高 × 宽 × 通道。训练读取的是数值数组。图里的调色、箭头、局部放大和对比度调整仅用于展示。各图色标可能不同，请按刻度比较数值。力、力矩、光流和网格保留 SDK 原始单位及坐标系，未转换到机器人坐标系。

> **空间对齐**　同一处接触在本例的深度图和光流图上靠右，在力图和三维网格上靠左。时间对齐不保证空间对齐。逐点融合前请先核对原点、方向、有效区域、分辨率和向量分量的符号。

## 深度

### depth

**压入深度图** · `Depth` · `128 × 128` · `float32`

每个位置的值代表传感器表面局部压入深度，单位为毫米。夹持时右侧出现斜向亮带，缓存中这一帧的最大值约为 0.215 mm。图中按传感器长宽比展示，默认存储为方形数组。

![压入深度由近零背景变为右侧的斜向亮带](tactile_examples/depth.png)

### coarse_depth

**粗深度图** · `CoarseDepth` · `60 × 36` · `float32`

保留 SDK 的低分辨率深度网格。图中能看到接触区域的大致范围，边缘呈阶梯状。这个输出有自己的网格和数值范围，不能用缩小后的 `depth` 替代。

![粗深度图中的低分辨率接触区域](tactile_examples/coarse_depth.png)

### fine_depth

**精细深度图** · `FineDepth` · `128 × 128` · `float32`

显示 SDK 单独给出的精细深度分量。对照 `depth` 可以看到相似的接触轮廓，两幅图的峰值不同。适合比较局部纹理和接触边缘。

![精细深度分量及接触边缘放大](tactile_examples/fine_depth.png)

## 力和力矩

### wrench

**单指六维合力与力矩** · `ForceResultant` · `6` · `float32`

顺序为 `[Fx, Fy, Fz, Tx, Ty, Tz]`。前三项是合力，后三项是力矩。每指每帧只有六个数，适合观察接触开始、持续和释放的过程。局部受力位置需要查看 `force_map`。

两行对应两指，左列为力，右列为力矩。虚线对应其他示例图的夹持时刻。此时 `0014` 的 Fz 约为 −1.2315，负号遵循 SDK 轴向约定。

![双指六维力与力矩时间曲线，虚线标记夹持时刻](tactile_examples/wrench.png)

### force_map

**局部三轴力分布** · `Force` · `35 × 20 × 3` · `float32`

每个网格点保存 `[Fx, Fy, Fz]`。左图用三轴力的模长定位接触区，右侧分别显示三个带符号的分量。在这次接触中，Fz 呈斜向负值带，Fx、Fy 的峰值分布在不同位置。

![力的总模长以及局部 Fx、Fy、Fz 三个分量](tactile_examples/force_map.png)

### force_norm

**法向力分布** · `ForceNorm` · `35 × 20 × 3` · `float32`

SDK 返回每个网格点的三分量向量。此帧的 X、Y 分量为零，Z 分量保留了接触带。若需要三轴力的标量模长，应对 `force_map` 使用 `np.linalg.norm(x, axis=-1)`。

![法向力的三个分量，示例中变化集中在 Z 方向](tactile_examples/force_norm.png)

## 光流和标记点

### flow

**二维光流场** · `Flow` · `60 × 36 × 2` · `float32`

每个网格点保存水平和垂直分量 `[u, v]`。右图颜色表示模长，箭头表示局部运动方向。这里左侧箭头偏向左，右侧箭头偏向上。它描述传感器表面形变，单帧不能直接判定物体是否打滑。

![光流全图、水平与垂直分量及局部矢量场](tactile_examples/flow.png)

### marker_2d

**标记点当前坐标** · `Marker2D` · `35 × 20 × 2` · `float32`

每个元素保存一个标记点在 SDK 图像坐标系中的 `[x, y]`。右图金圈是初始位置，青点是当前坐标。坐标对应 SDK 原始校正平面，叠加到缩放后的 `rectify` 上时要同步缩放坐标。

![标记点当前坐标与初始位置的局部对照](tactile_examples/marker_2d.png)

### marker_displacement

**标记点相对位移** · `Marker2D − Marker2DInit` · `35 × 20 × 2` · `float32`

工具逐点减去初始坐标，得到 `[Δx, Δy]`。接触前接近零，夹持时右侧出现明显位移。它以初始位置为参考，无需再与上一帧相减。与 `flow` 相比，采样位置、分辨率和数值尺度均有区别。

![标记点位移模长与方向，接触前后对照](tactile_examples/marker_displacement.png)

## 三维网格

### mesh_3d

**当前三维表面** · `Mesh3D` · `35 × 20 × 3` · `float32`

每个网格点保存当前位置 `[X, Y, Z]`。X 和 Y 的整体渐变来自网格本身的空间排布，Z 中的斜带显示局部压入。需要重建点云或表面时请保留三个坐标。

![三维网格当前位置的 X、Y、Z 坐标图](tactile_examples/mesh_3d.png)

### mesh_flow

**三维网格位移** · `Mesh3DFlow` · `35 × 20 × 3` · `float32`

展示网格点相对初始表面的三维变化。与 `mesh_3d` 对照，X、Y 中的规则坐标渐变消失，局部形变更清楚。第三个分量还保留了二维光流没有的轴向变化。

![网格位移的三个分量及各自的色标](tactile_examples/mesh_flow.png)

### mesh_norm

**网格法向形变** · `Mesh3DNorm` · `35 × 20 × 3` · `float32`

显示三维网格形变中的法向分量。此帧的变化集中在 Z 方向。它与 `force_norm` 的图案相似，但一个表示网格形变，一个表示力，应分别处理数值范围与单位。

![网格法向形变的三个分量](tactile_examples/mesh_norm.png)

## 校正图与差分图

### rectify

**校正触觉图** · `Rectify` · `224 × 128 × 3` · `uint8`

可以同时观察照明、表面纹理和黑色标记点。图中虚线框内的颜色和标记点位置随夹持发生变化。原始采集图仍保留在 `samples.mjpg` 中。

![校正触觉图的接触前后对照与局部放大](tactile_examples/rectify.png)

### difference

**差分图** · `Difference` · `224 × 128 × 3` · `uint8`

突出当前触觉图相对空载参考的外观变化。背景呈灰色，接触边缘呈彩色条带。SDK 提供的是编码后的字节图，静止区域也可能具有非零值。示例仅在显示时将对比度放大 4 倍。

![灰色背景上可见彩色接触差异](tactile_examples/difference.png)

### aug_difference

**增强差分图** · `AugDifference` · `224 × 128 × 3` · `uint8`

SDK 对差异信息进行增强。对照 `difference` 可以看到更明显的标记点和不同的背景纹理，适合比较这些视觉线索对模型的影响。

![增强差分图中的标记点与接触纹理](tactile_examples/aug_difference.png)

## 浮点图与纹理增强

### img_float

**浮点触觉图** · `ImgFloat` · `240 × 144 × 3` · `float32`

保留 SDK 的浮点图像输出，仍能看到照明渐变、标记点和接触纹理。与 `rectify` 的尺寸和数据类型不同，预处理时请先核对值域，避免再次除以 255。

![浮点图像中的照明、标记点及接触细节](tactile_examples/img_float.png)

### marker_free

**去标记图** · `ImgMarkerFree` · `240 × 144 × 3` · `float32`

抑制周期性的标记点纹理，保留较连续的表面颜色和接触外观。与 `img_float` 对照，可以观察去掉标记点后还保留了哪些接触线索。

![去标记后保留的连续颜色和接触区域](tactile_examples/marker_free.png)

### marker_enhance

**标记点增强图** · `ImgMarkerEnhance` · `240 × 144 × 1` · `float32`

亮点对应增强后的标记点响应。输出是一张带单通道维度的图像。若需要每个标记点的坐标或位移，请使用 `marker_2d` 或 `marker_displacement`。

![黑底上的单通道标记点响应](tactile_examples/marker_enhance.png)

### object_enhance

**接触纹理增强图** · `ImgObjEnhance` · `240 × 144 × 3` · `float32`

突出物体接触引起的局部颜色和纹理变化。右图可以看到斜向接触边缘。它保留连续的三通道响应，不能直接当作二值接触掩码。示例仅在显示时将对比度放大 2.6 倍。

![接触纹理增强后出现的局部斜向色带](tactile_examples/object_enhance.png)

<a id="generate"></a>

## 生成特征

在母集根目录执行命令。示例使用 `003`，请按 `config/episodes.jsonl` 中的 `trial` 替换，保留前导零。先确认该试次具有空载参考，缺失清单见 `config/info.json` 中的 `online.xense.missing_zero_trials`。

**准备环境**　推荐 Linux x86-64 上的独立 CPython 3.10 环境，也可用 3.12。依赖清单含 `xensesdk==2.4.1` 和标准版 OpenCV。同一环境请避免混装 `opencv-python-headless`。无桌面镜像需提供 `libGL.so.1` 和 `libglib-2.0.so.0` 等系统库。首次使用按 [母集 README](README.md) 校验文件并安装依赖。只读取已生成的数组时，`TactileReader` 仅需 NumPy。

```bash
# 先生成一条试次的四种默认特征
python tools/generate_tactile.py --trials 003 --features depth wrench force_map flow

# 按需追加特征，保留已有结果
python tools/generate_tactile.py --trials 003 --features marker_displacement rectify

# 只保存 X3 对应的触觉帧，单独命名版本
python tools/generate_tactile.py --trials 003 --features depth wrench --fps 30 --version x3
```

默认值见 [tactile.yaml](tools/tactile.yaml)。可以将配置复制到母集外，用 `--config ../my_tactile.yaml` 覆盖部分字段，命令行优先。

| 参数 | 用法 |
| --- | --- |
| `--trials 003 004` 或 `--all` | 必须明确选择试次或全量。图像类特征占用空间较大，建议先试一条 |
| `--sensors 0014` | 只解算指定通道。默认按母集记录的顺序处理双指 |
| `--fps 120` 或 `--fps 30` | 120 保留窗口内全部有效触觉帧。30 保留 Parquet 已匹配的有效帧并去重。均不插值 |
| `--depth-size 224 128` | 按高、宽设置 `depth` 和 `fine_depth`。默认 128 × 128 |
| `--image-size 224 128` | 设置校正、差分和增强差分图的高、宽。上述两个尺寸在 YAML 中设为 `null` 可保留原尺寸 |
| `--version v2` | 默认 `v1`。更换该特征的分辨率、采样率或 SDK 版本后使用新版本 |
| `--cache ../my_features` | 让特征存到独立磁盘或可写目录。读取时传入相同的 `cache` |
| `--verify` | 复核已有特征数组的 SHA-256。缺失的特征仍会生成 |

<a id="read"></a>

## 读取训练样本

以下示例从母集找到指定试次的第一个 episode。实际训练可直接传入逐帧 Parquet 的一行。先完成上面的第一条生成命令。

```python
import json
from pathlib import Path
import pyarrow.parquet as pq
from tools.tactile_reader import TactileReader

root, trial = Path("."), "003"
info = json.loads((root / "config/info.json").read_text())
episodes = (json.loads(s) for s in (root / "config/episodes.jsonl").read_text().splitlines())
idx = next(ep["episode_index"] for ep in episodes if ep["trial"] == trial)
path = root / info["data_path"].format(episode_index=idx, episode_chunk=idx // info["chunks_size"])
row = pq.read_table(path).slice(0, 1).to_pylist()[0]

reader = TactileReader(root, ["depth", "wrench"])
batch = reader.read_row(row, history_steps=4)
print(reader.sensors, batch["depth"].shape, batch["wrench"].shape)
print(batch["valid"], batch["frame"], batch["center_pi_ns"])

# 只有 Pi 曝光时间时，取各指截至该时刻的最后一个已缓存样本
by_time = reader.read_at(trial, row["exposure_center_pi_ns"])

# 按试次读取单指的只读内存映射
ids, centers, arrays = reader.stream(trial, reader.sensors[0])
print(ids[0], centers[0], arrays["wrench"][0])
```

- 输出维度为 `[历史步, 指, ...]`，时间从旧到新，指顺序见 `reader.sensors`。默认配置下双指四步的深度形状为 `[4, 2, 128, 128]`，六维力为 `[4, 2, 6]`。
- 历史步按照已缓存的有效帧排列。开头不足时填零，索引和时间戳置为 −1。训练时使用 `valid` 掩码，避免将缺失数据当作零接触。可通过 `frame` 和 `center_pi_ns` 检查跳帧与时间间隔。
- 可传 `TactileReader(root, {"depth": "x3", "wrench": "x3"})` 指定每种特征的版本。组合读取要求同一指的帧索引及时间戳完全一致。只生成一指时传 `sensors=["0014"]`。
- 逐帧训练集不会复制特征目录。读取器的 `root` 指向母集。若使用外部存储，额外传入 `cache=...`。

<a id="alignment"></a>

## 帧对齐与校验

在线逐帧导出对两指分别做严格因果匹配（`online.match_policy=strict_causal`）。每指选取窗口内曝光中心不晚于 X3 的最后一张有效触觉帧。训练时读取 Parquet 中的 `frame_0013`、`frame_0014` 和 `center_pi_ns_0013`、`center_pi_ns_0014`。窗口开头尚无历史时对应两列为 null，请检查 `tactile_valid_0013` 和 `tactile_valid_0014`。原始 `center_matches.csv` 为采集端最近帧记录，仅供追溯。

`read_row` 检查原帧号和时间戳，并拒绝晚于视觉曝光的触觉帧。`stream` 返回数组的下标不等于原始帧号。按帧号查找时，用 `np.searchsorted(ids, frame)` 后还需判断下标是否越界，以及 `ids[i] == frame` 是否成立。

每次按试次、通道和原采集零点建立型号 Solver，一次请求本次缺少的输出。特征单独存入 `tactile_features/<名称>/<版本>/<试次>/<通道>/`。

| 文件 | 内容 |
| --- | --- |
| `values.npy` | 第一维为样本数，后续维度见各表征说明 |
| `frames.npy` | 原始触觉帧号，允许间断 |
| `center_pi_ns.npy` | 校正后的 Pi 曝光中心时间，整数纳秒 |
| `meta.json` | 传感器、零点版本、SDK、源文件清单摘要、参数、形状和数组校验值 |

生成器不会改动原始数据或根校验清单。中断后重跑将跳过已完成的组，默认核对来源清单、参数与数组规格。`TactileReader(..., verify=True)` 可在首次加载各组时复核数组校验值。跨机器使用时请保留母集清单、配置和所需特征目录。

<a id="sdk"></a>

## 直接调用 SDK 解算一帧

适用于带 `online.xense` 的母集和逐帧训练集。每条试次的 `sensors/<试次>/xense.json` 按通道保存型号和完整序列号，`zero.bin` 保存该次采集的双路空载参考，`x3/capture.json` 保留采集记录。旧采集可能缺少其中的文件。查看 `online.xense.missing_zero_trials` 可找到没有空载参考的试次。原图的空载参考与待解算帧均使用 480×640×3 的 BGR uint8 数组。不要混用不同试次或不同指的参考图。

在安装了 Xense SDK、NumPy 和 OpenCV 的环境中，从母集或逐帧训练集根目录执行以下示例。将试次和通道换成目标值。示例读取窗口内第一张有效帧，训练时请按 Parquet 的有效标记和原始触觉帧号取图。

```python
import csv, json
from pathlib import Path
import cv2
import numpy as np
from xensesdk import Sensor
from tools.xense_reference import load_reference

folder, channel = Path("sensors/003"), "0013"
model, serial, reference = load_reference(folder, channel)
stream = folder / f"tactile_{channel}"
window = json.loads((folder / "window.json").read_text())
offset = json.loads((folder / "validity_pi_ns.json").read_text())["tactile_center_add_ns"]
with (stream / "frames.csv").open(encoding="utf-8-sig") as f:
    row = next(r for r in csv.DictReader(f) if int(r["error"]) == 0 and int(r["bytes"]) > 0
               and window["start_ns"] <= int(r["pi_ns"]) + offset < window["stop_ns"])
with (stream / "samples.mjpg").open("rb") as f:
    f.seek(int(row["offset"]))
    frame = cv2.imdecode(np.frombuffer(f.read(int(row["bytes"])), np.uint8), cv2.IMREAD_COLOR)
solver = Sensor.createSolver(sensor_type=model)
try:
    solver.calibrateSensor(raw_image=reference)
    depth, wrench = solver.selectSensorInfo(
        Sensor.OutputType.Depth, Sensor.OutputType.ForceResultant, raw_image=frame,
        capture_timestamp=(int(row["pi_ns"]) + offset) / 1e9,
    )
    print(serial, depth.shape, wrench.shape)
finally:
    solver.release()
```

示例按型号创建 Solver。若要使用设备专属标定，请自行提供与完整序列号对应的 runtime 文件。母集不包含设备专属 runtime。

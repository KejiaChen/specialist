# Specialist 数据处理工作台 · 开发指南

工作台负责从采集归档到母集发布，再从已发布的母集导出训练集。日常操作见 [工作台使用说明](../../docs/processing_workbench.md) 和 [在线导入说明](../../docs/online_x3_local_import.md)。本文件供维护工作台的人使用，不会复制到母集。

## 从哪里开始

下面的命令在 Specialist 仓库根目录执行。桌面入口使用系统 Python 和 Tk，计算任务由项目 `.venv` 执行。

```bash
/usr/bin/python3 scripts/process_workbench/specialist_workbench.py
.venv/bin/python scripts/process_workbench/view_export.py --help
.venv/bin/python scripts/process_workbench/view_vicon.py --help
```

[桌面安装脚本](install_workbench.sh) 和已安装的快捷方式使用同一个入口。界面实现在 [ui/main_window.py](ui/main_window.py)。需要追踪某个按钮触发了什么任务时，先看界面传给 `jobs.launch` 的 action，再看 [core/jobs.py](core/jobs.py) 的 `Job.execute`。

## 模块与数据流

| 要修改的功能 | 主要代码 | 职责 |
| --- | --- | --- |
| 窗口、设备选择、导入和导出对话框 | [ui/](ui/) | 收集参数、发起任务、显示结果 |
| 后台任务与路径 | [core/jobs.py](core/jobs.py) · [core/paths.py](core/paths.py) · [core/devices.py](core/devices.py) | 批次锁、进度、进程身份、停止请求、源码路径和设备配置 |
| 在线回传、离线归档、校验 | [ingestion/](ingestion/) | `online_archive.py` 与 `offline_archive.py` 区分来源，`pi_transfer.py` 负责有线回传，`verification.py` 管理校验记录 |
| 在线时间同步与重建 | [reconstruction/](reconstruction/) | `timing.py`、`sd57_clock.py` 和 `realign.py` 处理时间，`base.py` 创建基础层，`pipeline.py` 编排重建 |
| Vicon 评分和分级 | [vicon/](vicon/) | `evaluation.py` 处理在线评估，`report.py` 读取报告，`quality.py` 提供可随母集发布的分级规则 |
| 构建母集 | [mother/builder.py](mother/builder.py) · [mother/package.py](mother/package.py) | `make_mother` 组织试次，`states.py` 准备状态，`sensors.py` 保存传感器快照，`camera_profiles.py` 收集标定，`package.py` 发布文件 |
| 从已有母集导出训练集 | [training/](training/) | `settings.py` 和 `recipe.py` 解析参数，`export.py` 写入训练集，`windows.py` 生成窗口，`joints.py` 和 `joint_kinematics.py` 计算关节标签 |
| 图像规格、视场和视频处理 | [vision/](vision/) | 图像格式、相机裁剪和标定视频转换 |
| 触觉对齐、离线解算及读取 | [tactile/](tactile/) | `alignment.py` 匹配曝光，`xense_reference.py` 解析零点，`generate.py` 生成特征，`reader.py` 供训练端读取 |
| 训练集回放、Vicon 对比 | [visualization/](visualization/) | 两个查看器都在独立进程中运行 |
| 相机配置与触觉默认值 | [configs/](configs/) | `x3_usb4k.json` 在工作站使用，`tactile.yaml` 随带触觉的母集发布 |
| 母集文档、触觉示例图片 | [templates/](templates/) | [母集说明模板](templates/README.md) 和 [触觉指南](templates/TACTILE.md) 及配图 |

### 两条导出路径

桌面导出共用 `mother.builder.preview` 和 `mother.builder.export`。这两个函数仍负责分派，避免界面和命令行各维护一套策略。

1. **生成母集**　读取归档和重建结果，按配置使用 Vicon 评分。`make_mother` 在暂存目录生成逐帧数据，交给 `mother.package.package` 和 `bundle`。在线试次还带传感器快照。校验通过后发布目录。
2. **生成训练集**　指定已发布的母集，由 `training.export.make_training` 读取配置、视频和 Parquet，再生成逐帧或窗口数据。云端同一份导出实现通过 `tools/export.py` 启动。

触觉特征按需从母集单独生成。训练时按逐帧 Parquet 的原始触觉帧号、校正时间和有效掩码取值。不要将特征缓存的数组下标当作原始帧号。

## 入口和兼容性

新代码直接从所在功能包导入。

```python
from scripts.process_workbench.core import jobs
from scripts.process_workbench.mother import builder
from scripts.process_workbench.training import export
from scripts.process_workbench.tactile.reader import TactileReader
```

- 根目录的 Python 脚本保留旧的启动路径。`workbench_jobs.py` 的绝对路径同时用于启动和核验后台进程，调整入口时要检查启动、识别和停止三处。`workbench_training.py` 通过标准输入接收预览配置。
- [包初始化文件](__init__.py) 将 [_compat/](_compat/) 追加到模块搜索路径。历史导入如 `scripts.process_workbench.meta_package` 会按需转到 `mother.package`，两者共享同一个模块对象。请在功能包中维护实现。
- [core/paths.py](core/paths.py) 中 `ROOT` 为 Specialist 仓库，`WORKSPACE` 为包含 DECO、openpi、specialist_sim 的上级工作区。`WORKBENCH`、`CONFIGS`、`TEMPLATES` 指向本目录和资源。`training.settings.ROOT` 沿用历史语义，在工作站指向 `WORKSPACE`。
- 系统 Python 启动的界面不应在导入时加载 Rerun、MuJoCo 或 SDK。`ruff.toml` 为本目录保留 Python 3.10 语法兼容性。后台仍使用仓库指定的 Python 环境。

## 母集独立运行的约定

打包映射在 [mother/package.py](mother/package.py)。源文件可以分目录，发布后的命令和文件名保持稳定。

| 源码 | 母集内路径 | 发布条件 |
| --- | --- | --- |
| `training/export.py` | `tools/export.py` | 所有母集 |
| `training/settings.py` | `tools/training_export_settings.py` | 所有母集 |
| `tactile/alignment.py` | `tools/tactile_alignment.py` | 所有母集，逐帧导出器会导入它 |
| `tactile/generate.py`、`tactile/reader.py` | `tools/generate_tactile.py`、`tools/tactile_reader.py` | 含 `sensors/` |
| `configs/tactile.yaml` | `tools/tactile.yaml` | 含 `sensors/` |
| `templates/README.md` | `README.md` | 所有母集，按是否含触觉插入指南链接 |
| `templates/TACTILE.md`、`templates/tactile_examples/` | `TACTILE.md`、`tactile_examples/` | 含 `sensors/` |

新增随母集发布的代码时，检查以下四项。

1. 在 `PORTABLE_TOOLS` 或 `TACTILE_TOOLS` 中登记源码与发布名。避免同名覆盖。相机库、机器人模型和训练读取器由 `bundle` 分别复制。
2. 同时验证仓库内的包导入和发布后脚本的同目录导入。发布工具不能依赖开发机上的 `scripts` 包、绝对路径或当前工作目录。
3. 在 `bundle` 的依赖列表声明运行依赖。PyArrow 的 `to_pandas_dtype()` 会使用 pandas。Xense SDK 使用标准版 OpenCV，无触觉母集使用 headless 版。MuJoCo 只在生成关节标签时需要。
4. 在写入 `SHA256SUMS` 前放齐文件。已发布数据可能共享硬链接。测试使用临时副本，不在原始母集上覆盖文件。

## 验证改动

在仓库根目录运行。无桌面的 Linux 主机可以使用 Xvfb 固定分辨率和 DPI，避免字体缩放影响 Tk 表格的宽度断言。

```bash
.venv/bin/ruff check scripts/process_workbench tests/integration/test_workbench_layout.py
.venv/bin/ruff format --check scripts/process_workbench tests/integration/test_workbench_layout.py

xvfb-run -a -s '-screen 0 1440x900x24 -dpi 96' .venv/bin/python -m pytest -q \
  tests/integration/test_workbench*.py tests/integration/test_mother_performance.py \
  tests/integration/test_online_verification.py tests/integration/test_vicon_quality.py \
  tests/integration/test_view_vicon.py tests/integration/test_xense_export.py \
  tests/unit/test_workbench*.py tests/unit/test_online*.py tests/unit/test_pi_transfer.py \
  tests/unit/test_calibrated_fov.py tests/unit/test_meta_export.py tests/unit/test_audio_pairing.py
.venv/bin/python -m pytest -q tests/unit/record/test_audio_state.py
```

[目录和打包测试](../../tests/integration/test_workbench_layout.py) 检查历史导入、入口、Python 3.10 语法、迁移到含空格路径后的工具和校验清单。涉及发布依赖时，还应将一份带实采试次的母集副本移到仓库外，在独立的 Python 3.10 环境里从副本根目录运行下列命令。请将 `003` 换成副本已有的试次，输出目录应为空闲的新路径。

```bash
unset PYTHONPATH
sha256sum -c SHA256SUMS --quiet
python -m pip install -r tools/requirements.txt
python tools/export.py --preset 'DECO · 逐帧 TCP' --output ../deco_check
python tools/generate_tactile.py --trials 003 --fps 30 --version smoke
python tools/generate_tactile.py --trials 003 --fps 30 --version smoke --verify
```

检查导出的帧数、试次划分和匹配帧号。使用 `TactileReader` 时传入 `version="smoke"`。同一行按帧号与曝光时间查询应得到相同的有效帧，重复生成应跳过已有缓存。

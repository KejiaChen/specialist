"""Shared export settings. Source discovery is available on the desktop only."""

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

if __package__:
  from scripts.reconstruction_reports import read_table, uses_legacy_audio_window
  from scripts.utils.after_processing_exclusions import read_exclusions
  from scripts.utils.archive_exclusions import MANIFEST, excluded_names

  from ..core.paths import WORKSPACE as ROOT
  from ..vicon import quality as vicon_quality
  from ..vision.image_config import (
    CURRENT,
    ONLINE,
    OPENPI_INPUT_SIZE,
    TRAINING_FPS,
    VIDEO_HZ,
    ImageSpec,
  )
else:
  import vicon_quality
  from image_config import (
    CURRENT,
    ONLINE,
    OPENPI_INPUT_SIZE,
    TRAINING_FPS,
    VIDEO_HZ,
    ImageSpec,
  )

  ROOT = Path(__file__).resolve().parent

DECO = ROOT / "DECO"
VIRTUAL = DECO / "config/fr3_x3_joint_first_tcp.json"
if not __package__:
  VIRTUAL = ROOT / VIRTUAL.name
DEFAULT_HISTORY_STEPS = 1
MOTHER_NAME = re.compile(r"meta(?:_v([1-9][0-9]*))?")
ACTIONS = {
  "ee_relative": "当前 TCP 系 · 各未来位姿相对观测帧（10 维）",
  "base_delta": "FR3 基座系 · 相邻帧末端增量（7 维）",
  "tool_delta": "前一帧 TCP 系 · 相邻帧末端增量（7 维）",
  "joint_absolute": "绝对关节位置（8 维）",
  "joint_velocity": "关节速度 rad/s（8 维）",
}
STATES = {
  "ee_relative": "末端位姿（相对当前 TCP）",
  "ee_pose": "末端绝对位姿（重建世界系）",
  "joint_position": "七轴关节位置",
  "opening": "夹爪开度",
}
# Each preset defines both the observation layout and the action convention.
PRESETS = {
  "DECO · 逐帧 TCP": ("frames", ["ee_relative", "opening"], "ee_relative", 16),
  "openpi · 末端相对 H16": ("windows", ["ee_relative", "opening"], "ee_relative", 16),
  "openpi · 末端相对 H50": ("windows", ["ee_relative", "opening"], "ee_relative", 50),
  "openpi · FR3 关节 H50": (
    "windows",
    ["joint_position", "opening"],
    "joint_absolute",
    50,
  ),
  "DECO · FR3 关节 H16": (
    "windows",
    ["ee_relative", "opening", "joint_position"],
    "joint_absolute",
    16,
  ),
  "自定义窗口": (
    "windows",
    ["ee_relative", "opening"],
    "ee_relative",
    16,
  ),  # Older saved recipes
  "openpi · 自定义窗口": ("windows", ["ee_relative", "opening"], "ee_relative", 16),
  "DECO · 自定义窗口": ("windows", ["ee_relative", "opening"], "ee_relative", 16),
}


# A separate file per preset lets independent workbench windows save different presets.
PRESET_DIR = Path.home() / ".config/specialist-workbench/training_presets"


def builtin_recipe(name):
  _, states, action, horizon = PRESETS[name]
  return dict(
    preset=name,
    states=states.copy(),
    action=action,
    horizon=horizon,
    history_steps=DEFAULT_HISTORY_STEPS,
    fps=VIDEO_HZ,
    width=ImageSpec().output_size[0],
    height=ImageSpec().output_size[1],
    fov_deg=ImageSpec().fov_deg,
    offset_x=ImageSpec().offset_x,
    offset_y=ImageSpec().offset_y,
    measured="",
    calibration="",
  )


def preset_defaults(name):
  recipe = builtin_recipe(name)
  try:
    saved = json.loads((PRESET_DIR / f"{name}.json").read_text(encoding="utf-8"))
  except FileNotFoundError:
    return recipe
  if isinstance(saved, dict):
    # Older presets have no explicit history preference.
    saved.setdefault("history_steps", DEFAULT_HISTORY_STEPS)
    saved.setdefault("fps", VIDEO_HZ)
    # Former independent DECO controls must not override the actual export size.
    saved.pop("model_width", None)
    saved.pop("model_height", None)
    if "fov_deg" not in saved:
      for key in ("width", "height", "fov_deg", "offset_x", "offset_y"):
        saved[key] = recipe[key]
    history_steps(saved)
  if (
    not isinstance(saved, dict)
    or saved.keys() != recipe.keys()
    or saved["preset"] != name
  ):
    raise ValueError(f"预设文件格式错误：{name}")
  if (
    saved["action"] not in ACTIONS
    or not isinstance(saved["states"], list)
    or any(k not in STATES for k in saved["states"])
  ):
    raise ValueError(f"预设观测或动作字段无效：{name}")
  return saved


def save_preset_defaults(recipe):
  validate_recipe(recipe)
  PRESET_DIR.mkdir(parents=True, exist_ok=True)
  dest = PRESET_DIR / (recipe["preset"] + ".json")
  with tempfile.NamedTemporaryFile(
    "w", encoding="utf-8", dir=PRESET_DIR, delete=False
  ) as stream:
    tmp = Path(stream.name)
    try:
      json.dump(recipe, stream, ensure_ascii=False, indent=2)
      stream.flush()
      tmp.replace(dest)
    finally:
      tmp.unlink(missing_ok=True)


def history_steps(recipe):
  steps = recipe.get("history_steps", DEFAULT_HISTORY_STEPS)
  if type(steps) is not int or steps < 1:
    raise ValueError("观测历史步数须为正整数，最小为 1（仅当前帧）")
  return steps


def dataset_name(recipe):
  framework = "deco" if recipe["preset"].startswith("DECO") else "openpi"
  states = recipe["states"]
  obs = "_".join(field for field in states if field != "opening")
  if not obs:
    obs = "opening" if states else "rgb"
  elif "opening" not in states:
    obs += "_no_opening"
  action = {
    "ee_relative": "ee_relative",
    "tool_delta": "delta_ee",
    "base_delta": "base_ee",
    "joint_absolute": "joint_position",
    "joint_velocity": "joint_velocity",
  }[recipe["action"]]
  frames = "_frames" if PRESETS[recipe["preset"]][0] == "frames" else ""
  if recipe.get("fps", VIDEO_HZ) != VIDEO_HZ:
    frames += f"_{recipe['fps']}hz"
  steps = history_steps(recipe)
  if steps != 2:
    obs += f"_hist{steps}"
  if recipe.get("fov_deg") is not None:
    frames += f"_hfov{recipe['fov_deg']:g}"
  return f"{framework}_obs_{obs}_act_{action}_h{recipe['horizon']}_{recipe['width']}x{recipe['height']}{frames}"


def available_name(name, taken):
  candidate = name
  version = 1
  while taken(candidate):
    version += 1
    candidate = f"{name}_v{version}"
  return candidate


def export_layout(training_dir, recipes):
  names = []
  for recipe in recipes:
    names.append(available_name(dataset_name(recipe), names.__contains__))
  group = names[0] if len(names) == 1 else f"{names[0]}_plus_{len(names) - 1}"
  name = available_name(
    group, lambda candidate: os.path.lexists(training_dir / candidate)
  )
  return training_dir / name, names


def needs_joints(recipe):
  return "joint_position" in recipe["states"] or recipe["action"].startswith("joint_")


def mother_recipe(online=False):
  fmt = ONLINE if online else CURRENT
  return dict(
    builtin_recipe("DECO · 逐帧 TCP"),
    width=fmt.size,
    height=fmt.size,
    fov_deg=None,
  )


def mother_versions(ds):
  training = ds / "single/training"
  versions = {}
  for path in training.glob("meta*"):
    match = MOTHER_NAME.fullmatch(path.name)
    if match and all(
      (path / "config" / file).is_file()
      for file in ("info.json", "episodes.jsonl", "tasks.jsonl")
    ):
      versions[path.name] = int(match[1] or 1)
  return sorted(versions, key=versions.get, reverse=True)


def validate(options):
  if options.get("vicon_filter", "all") not in vicon_quality.FILTERS:
    raise ValueError("未知的 Vicon 等级筛选条件")
  recipes = options["recipes"]
  if options.get("mother"):
    if not options["task"].strip() or not options["prompt"].strip():
      raise ValueError("请填写任务名和任务指令")
    if not 0 < options["validation_percent"] < 100:
      raise ValueError("验证集比例须大于 0 且小于 100")
    if recipes != [mother_recipe(options.get("online"))]:
      raise ValueError("母集只保存对应采集模式的原频率逐帧数据，请重新打开工作台")
    if options["split_file"] and not Path(options["split_file"]).is_file():
      raise ValueError("请指定母集 config/episodes.jsonl 或训练集 meta/episodes.jsonl")
  elif not MOTHER_NAME.fullmatch(options.get("source", "")):
    raise ValueError("请先导出母集并选择母集版本")
  if not recipes:
    raise ValueError("至少需要一个输出配置")
  for recipe in recipes:
    validate_recipe(recipe)


def size_notice(r):
  size = r["width"], r["height"]
  if r["preset"].startswith("DECO") or size == OPENPI_INPUT_SIZE:
    return ""
  w, h = OPENPI_INPUT_SIZE
  return f"训练视频 {size[0]}×{size[1]}，OpenPI 将在模型输入前缩放到 {w}×{h}。"


def image_spec(r):
  return ImageSpec(
    fov_deg=r["fov_deg"],
    offset_x=r["offset_x"],
    offset_y=r["offset_y"],
    output_size=(r["width"], r["height"]),
    allow_black_corners=r.get("allow_black_corners", ImageSpec.allow_black_corners),
  )


def validate_recipe(r):
  history_steps(r)
  if r.get("fov_deg") is not None:
    image_spec(r)
  for key in ("width", "height", "fps", "horizon"):
    if key in r and type(r[key]) is not int:
      raise ValueError(f"{key} 必须为整数")
  if r.get("fps", VIDEO_HZ) not in TRAINING_FPS:
    raise ValueError("训练采样频率须为 30、15、10 或 5 Hz")
  if r["preset"] not in PRESETS or r["action"] not in ACTIONS:
    raise ValueError("未知的导出预设或动作")
  if set(r["states"]) - STATES.keys() or len(r["states"]) != len(set(r["states"])):
    raise ValueError("观测字段无效")
  if min(r["width"], r["height"]) < 2 or r["width"] % 2 or r["height"] % 2:
    raise ValueError("H.264 图像宽、高须为正偶数")
  if r["horizon"] < 1:
    raise ValueError("chunk size 须为正整数")
  if PRESETS[r["preset"]][0] == "frames":
    if r.get("fps", VIDEO_HZ) != VIDEO_HZ:
      raise ValueError("逐帧 TCP 预设固定为 30 Hz")
    if (r["states"], r["action"]) != (["ee_relative", "opening"], "ee_relative"):
      raise ValueError("自定义观测或动作请选窗口预设")
  if needs_joints(r) or r["action"] == "base_delta":
    if not Path(r["calibration"]).is_file():
      raise ValueError("请选择 FR3 坐标标定 JSON")
    c = json.loads(Path(r["calibration"]).read_text())
    if r["action"] == "base_delta" and "base_from_world_xyz_xyzw" not in c:
      raise ValueError("基座系增量需要实际的 base_from_world_xyz_xyzw 标定")
    if c.get("placement") != "align_first_tcp" and "base_from_world_xyz_xyzw" not in c:
      raise ValueError("标定文件缺少基座变换或首帧放置配置")
    if needs_joints(r) and not r["measured"] and len(c.get("initial_q_rad", [])) != 7:
      raise ValueError("连续 IK 的标定文件需要七维 initial_q_rad")
    if needs_joints(r) and r["measured"] and not Path(r["measured"]).is_dir():
      raise ValueError("请选择实测关节 NPZ 文件夹")
    if r["measured"] and c.get("placement") == "align_first_tcp":
      raise ValueError("实测关节需要实际基座标定")


def vicon_passed(state, n):
  return state.get("pairs", {}).get(n, {}).get("status") == "pass"


def batch_rows(ds, state, *, vicon_only=False):
  if vicon_only and not state.get("pair_ready"):
    raise ValueError("请先完成本批 Vicon 时间配对，或取消屏蔽未匹配试次")
  records = ds / MANIFEST
  marked = excluded_names(records.read_bytes()) if records.exists() else {}
  omitted = read_exclusions(ds)
  _, build = read_table(Path(state["build"]) / "reconstruction.csv")
  kept, skipped = {}, {}
  for row in state["rows"]:
    n = row["trial"]
    if row["excluded"] or row["recording"] in marked:
      skipped[n] = "采集排除"
    elif n in omitted:
      skipped[n] = "后处理排除"
    elif vicon_only and not vicon_passed(state, n):
      skipped[n] = "Vicon 时间配对未通过"
    elif (
      build.get(n, {}).get("state_status") not in {"built", "reused"}
      or not build[n]["state_rrd"]
      or not Path(build[n]["state_rrd"]).is_file()
    ):
      skipped[n] = "缺少有效 state"
    elif uses_legacy_audio_window(build[n]):
      raise ValueError(
        "本批仍使用结束音响起时截断的旧版 state。请先运行「X3 重建」，"
        "复用已有轨迹，更新到结束音播完再截取。"
      )
    else:
      kept[n] = build[n]
  return kept, skipped


def split_trials(ids, options):
  if options["split_file"]:
    split = {}
    for line in Path(options["split_file"]).read_text().splitlines():
      ep = json.loads(line)
      n, part = ep["trial"], ep["split"]
      if part not in ("train", "val") or split.setdefault(n, part) != part:
        raise ValueError(f"试次 {n} 的划分无效")
    if missing := set(ids) - split.keys():
      raise ValueError("已有划分缺少试次：" + " ".join(sorted(missing)))
    return {n: split[n] for n in ids}
  order = sorted(
    ids, key=lambda n: hashlib.sha256(f"{options['task']}:{n}".encode()).digest()
  )
  count = (
    min(len(order) - 1, max(1, round(len(order) * options["validation_percent"] / 100)))
    if order
    else 0
  )
  return {
    n: ("val" if i >= len(order) - count else "train") for i, n in enumerate(order)
  }

"""Export calibrated videos, windows or DECO frames from a Specialist snapshot."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from copy import deepcopy
from functools import partial
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

if __package__:
  from ..tactile.alignment import MATCH_POLICY, causal_columns
  from ..vicon import quality as vicon_quality
  from ..vision import calibrated_video
  from ..vision.image_config import (
    TRAINING_FPS,
    VIDEO_HZ,
    WRIST,
    image_format,
  )
  from . import recipe as recipe_yaml
  from . import settings
  from .windows import labels, window_table, write_deco_config
else:
  import calibrated_video
  import recipe_yaml
  import training_export_settings as settings
  import vicon_quality
  from image_config import (
    TRAINING_FPS,
    VIDEO_HZ,
    WRIST,
    image_format,
  )
  from tactile_alignment import MATCH_POLICY, causal_columns
  from training_windows import labels, window_table, write_deco_config


ROOT = settings.ROOT
needs_joints = settings.needs_joints
history_steps = settings.history_steps


def is_frames(recipe):
  return settings.PRESETS[recipe["preset"]][0] == "frames"


def source_recipes(options, info):
  if info.get("online") and not all(map(is_frames, options["recipes"])):
    raise ValueError("在线母集仅支持 DECO · 逐帧 TCP")
  if "camera_profiles" in info:
    return options["recipes"]
  if options.get("require_fov"):
    raise ValueError("此旧母集不含相机标定，无法设置 HFOV。请选择 meta_v4 或更新母集。")
  height, width, _ = info["features"][WRIST]["shape"]
  return [dict(r, width=width, height=height, fov_deg=None) for r in options["recipes"]]


def link_video(source, dest):
  dest.parent.mkdir(parents=True, exist_ok=True)
  try:
    dest.hardlink_to(source)
  except OSError:
    shutil.copyfile(source, dest)


def paths(root, info, i):
  values = dict(
    episode_index=i, episode_chunk=i // info["chunks_size"], video_key=WRIST
  )
  result = tuple(root / info[k].format(**values) for k in ("data_path", "video_path"))
  if any(not path.resolve().is_relative_to(root.resolve()) for path in result):
    raise ValueError("Data and videos must stay inside their dataset")
  return result


def features(table, video):
  result = {WRIST: video}
  for field in table.schema:
    dtype, shape = field.type, []
    while pa.types.is_fixed_size_list(dtype):
      shape.append(dtype.list_size)
      dtype = dtype.value_type
    name = (
      "string" if pa.types.is_string(dtype) else np.dtype(dtype.to_pandas_dtype()).name
    )
    result[field.name] = dict(dtype=name, shape=shape or [1], names=None)
  return result


def make_table(table, ep, recipe, fps, idx, total, *, joint_reader=None, base=None):
  stride = VIDEO_HZ // fps
  if len(table) != ep["length"] or not np.array_equal(
    table["frame_index"].to_numpy(), np.arange(len(table))
  ):
    raise ValueError(f"Invalid source frame indices for episode {ep['episode_index']}")
  if any(
    not np.all(table[k].to_numpy() == ep[k])
    for k in ("trial", "segment_index", "episode_index")
  ):
    raise ValueError("Source metadata and trajectory are inconsistent")
  times = table["capture_time_s"].to_numpy()
  source = table["source_image_row"].to_numpy()
  if (
    not np.isfinite(times).all()
    or np.any(np.abs(np.diff(times) * VIDEO_HZ - 1) > 0.5)
    or np.any(np.diff(source) != 1)
  ):
    raise ValueError(f"Discontinuous source segment in trial {ep['trial']}")
  length = len(times[::stride]) - recipe["horizon"]
  if length < recipe["history_steps"]:
    return None
  pos = np.array(table["tcp_position_m"].to_pylist())
  quat = np.array(table["tcp_quaternion_xyzw"].to_pylist())
  opening = table["gripper_opening_normalized"].to_numpy()
  if (
    not np.isfinite(pos).all()
    or not np.allclose(np.linalg.norm(quat, axis=1), 1, atol=1e-6)
    or not np.all((opening >= 0) & (opening <= 1))
  ):
    raise ValueError(f"Invalid TCP trajectory in trial {ep['trial']}")
  rotations = Rotation.from_quat(quat).as_matrix()
  # Solve/check joint labels on all captured frames before downsampling.
  joints = joint_reader(ep, times, source, pos, rotations) if joint_reader else None
  times = times[::stride]
  hist, chunk = labels(
    times,
    pos[::stride],
    rotations[::stride],
    opening[::stride],
    joints[::stride] if joints is not None else None,
    recipe,
    base,
  )
  return window_table(
    ep["trial"],
    ep["segment_index"],
    idx,
    total,
    times[:length],
    source[::stride][:length],
    hist,
    chunk,
    fps,
    stride,
  )


def load_source(root):
  config = root / "config"
  for path in (config / "tasks.jsonl", root / "tools/deco_template.yaml"):
    if not path.is_file():
      raise ValueError(f"母集缺少文件 {path}")
  info = json.loads((config / "info.json").read_text())
  image_format(info)
  del info["meta_format"]
  episodes = [
    json.loads(line) for line in (config / "episodes.jsonl").read_text().splitlines()
  ]
  parts, seen = {}, set()
  if not episodes or len(episodes) != info.get("total_episodes", len(episodes)):
    raise ValueError("母集分段清单不完整")
  for idx, ep in enumerate(episodes):
    n, part = ep["trial"], ep["split"]
    key = (n, ep["segment_index"])
    if (
      ep["episode_index"] != idx
      or ep["length"] < 1
      or key in seen
      or part not in ("train", "val")
      or parts.setdefault(n, part) != part
      or (idx and part == "train" and episodes[idx - 1]["split"] == "val")
    ):
      raise ValueError(f"母集试次 {n} 分段编号或划分错误")
    seen.add(key)
    for path in paths(root, info, idx):
      if not path.is_file():
        raise ValueError(f"母集缺少文件 {path}")
  return info, episodes


def align_online_table(table, folder, online):
  """Recompute from the snapshot even for older capture_nearest mother datasets."""
  window = json.loads((folder / "window.json").read_text())
  validity = json.loads((folder / "validity_pi_ns.json").read_text())
  columns = causal_columns(
    folder,
    online["sensors"],
    table["exposure_center_pi_ns"].to_numpy(),
    window,
    validity["tactile_center_add_ns"],
  )
  for key, values in columns.items():
    index = table.schema.get_field_index(key)
    if index == -1:
      table = table.append_column(key, pa.array(values))
    else:
      table = table.set_column(index, key, pa.array(values))
  return table


def build(
  root,
  stage,
  destination,
  recipe,
  fps,
  *,
  source_data=None,
  progress=None,
  joint_reader=None,
  base=None,
  metadata=None,
  frames=False,
):
  config = root / "config"
  original, source_episodes = source_data or load_source(root)
  info = deepcopy(original)
  selected = {ep["trial"] for ep in source_episodes}
  if "camera_profiles" in info:
    profiles = info["camera_profiles"]
    profiles["trials"] = {n: v for n, v in profiles["trials"].items() if n in selected}
  if online := info.get("online"):
    if not frames:
      raise ValueError("在线母集须用逐帧 TCP 导出以保留传感器和独立开度有效性")
    for trial in sorted(selected):
      if len(trial) != 3 or not trial.isascii() or not trial.isdigit():
        raise ValueError(f"无效的在线试次编号 {trial}")
      shutil.copytree(root / "sensors" / trial, stage / "sensors" / trial)
    for field in ("xense", "x3_profile"):
      data = online.get(field, {})
      if "by_trial" in data:
        data["by_trial"] = {n: v for n, v in data["by_trial"].items() if n in selected}
      if "missing_zero_trials" in data:
        data["missing_zero_trials"] = [
          n for n in data["missing_zero_trials"] if n in selected
        ]
    if "xense" in original["online"]:
      (stage / "tools").mkdir()
      shutil.copyfile(
        root / "tools/xense_reference.py", stage / "tools/xense_reference.py"
      )
  spec = settings.image_spec(recipe) if recipe.get("fov_deg") is not None else None
  if spec:
    cameras = calibrated_video.preflight(info, source_episodes, spec)
    info["features"][WRIST]["shape"] = spec.shape
    info["image"] = spec.config()
    info.pop("camera_profiles")
  else:
    height, width, _ = info["features"][WRIST]["shape"]
    recipe = dict(recipe, width=width, height=height)
  episodes, short = [], []
  total = 0
  for i, ep in enumerate(source_episodes):
    if progress:
      progress(ep["trial"], i, len(source_episodes))
    source, video = paths(root, info, ep["episode_index"])
    idx = len(episodes)
    path, target = paths(stage, info, idx)
    if frames:
      # Preserve source frame numbers, but make filtered LeRobot indices dense.
      path.parent.mkdir(parents=True, exist_ok=True)
      table = None
      if online := info.get("online"):
        table = align_online_table(
          pq.read_table(source), stage / "sensors" / ep["trial"], online
        )
        if not episodes:
          online["match_policy"] = MATCH_POLICY
          info["features"] = features(table, info["features"][WRIST])
      if info.get("vicon_filter", "all") != "all":
        if table is None:
          table = pq.read_table(source)
        for name, values in (
          ("episode_index", np.full(len(table), idx)),
          ("index", total + np.arange(len(table))),
        ):
          field = table.schema.field(name)
          table = table.set_column(
            table.schema.get_field_index(name), field, pa.array(values, type=field.type)
          )
      if table is None:
        shutil.copyfile(source, path)
      else:
        pq.write_table(table, path)
      episodes.append(
        dict(
          ep,
          episode_index=idx,
          windows=max(
            0, ep["length"] - recipe["horizon"] - recipe["history_steps"] + 1
          ),
        )
      )
    else:
      table = make_table(
        pq.read_table(source),
        ep,
        recipe,
        fps,
        idx,
        total,
        joint_reader=joint_reader,
        base=base,
      )
      if table is None:
        short.append([ep["trial"], ep["segment_index"]])
        continue
      if not episodes:
        info["features"] = features(table, info["features"][WRIST])
      path.parent.mkdir(parents=True, exist_ok=True)
      pq.write_table(table, path)
      episodes.append(
        dict(
          ep,
          episode_index=idx,
          video_frames=ep["length"],
          length=len(table),
          windows=len(table) - recipe["history_steps"] + 1,
        )
      )
    if spec:
      episodes[-1]["crop"] = calibrated_video.encode(
        video, target, cameras[ep["trial"]], spec, ep["length"]
      )
    else:
      link_video(video, target)
    total += episodes[-1]["length"]
  if not episodes:
    raise ValueError("No complete windows. Reduce chunk size or history steps.")
  cut = sum(ep["split"] == "train" for ep in episodes)
  if not cut:
    raise ValueError("No training windows")
  if cut == len(episodes):
    print("Warning: no validation windows. DECO training requires both splits.")
  if not frames:
    info.pop("frame_format")
    info.pop("pose_frame")
    info.update(
      video_stride=VIDEO_HZ // fps,
      prediction_steps=recipe["horizon"],
      action_representation=recipe["action"],
      observation_fields=recipe["states"],
      ee_pose_frame="reconstruction_world",
      opening="absolute_normalized_at_target",
      rotation_representation="rot6d_first_two_rows"
      if recipe["action"] == "ee_relative"
      else "rotvec_rad"
      if recipe["action"].endswith("_delta")
      else None,
    )
  skipped = dict(info.get("skipped_trials", {}))
  retained = {ep["trial"] for ep in episodes}
  for trial, _ in short:
    if trial not in retained:
      skipped[trial] = "连续曝光不足以生成样本"
  info.update(
    skipped_trials=skipped,
    fps=fps,
    total_frames=total,
    total_episodes=len(episodes),
    total_videos=len(episodes),
    total_chunks=(len(episodes) + info["chunks_size"] - 1) // info["chunks_size"],
    splits=dict(train=f"0:{cut}", val=f"{cut}:{len(episodes)}"),
    history_steps=recipe["history_steps"],
    export_settings=recipe,
    skipped_short_segments=short,
    repo_id=info["task_name"] + "_" + destination.name,
  )
  info.update(metadata or {})
  meta = stage / "meta"
  meta.mkdir()
  recipe_yaml.save(stage / recipe_yaml.FILENAME, recipe)
  (meta / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
  (meta / "episodes.jsonl").write_text(
    "".join(json.dumps(ep, ensure_ascii=False) + "\n" for ep in episodes)
  )
  shutil.copyfile(config / "tasks.jsonl", meta / "tasks.jsonl")
  write_deco_config(
    stage,
    destination,
    recipe,
    info,
    root / "tools/deco_template.yaml",
  )
  return dict(
    preset=recipe["preset"],
    episodes=len(episodes),
    frames=total,
    windows=sum(ep["windows"] for ep in episodes),
    short_segments=len(short),
    history_steps=recipe["history_steps"],
    skipped=skipped,
  )


def transform(values):
  v = np.array(values, dtype=float)
  if (
    v.shape != (7,)
    or not np.isfinite(v).all()
    or not np.isclose(np.linalg.norm(v[3:]), 1)
  ):
    raise ValueError("标定需要 xyz 和单位四元数 xyzw")
  m = np.eye(4)
  m[:3, :3], m[:3, 3] = Rotation.from_quat(v[3:]).as_matrix(), v[:3]
  return m


def measured_index(folder):
  index = {}
  for path in Path(folder).glob("*.npz"):
    with np.load(path, allow_pickle=False) as data:
      key = (str(data["trial"]), int(data["source_image_row"][0]))
    if key in index:
      raise ValueError(f"重复的实测标签：{key}")
    index[key] = str(path)
  return index


def read_joints(
  work, rec, n, row, times, segment, pos, rot, flange, calibration, measured
):
  world = np.tile(np.eye(4), (len(pos), 1, 1))
  world[:, :3, 3], world[:, :3, :3] = pos, rot
  source, dest = work / "segment.npz", work / "joints.npy"
  np.savez(
    source,
    world_tcp=world,
    flange_tcp=flange,
    times=times,
    rows=segment,
    trial=n,
    state_rrd_digest=row.get("state_rrd_digest", ""),
  )
  path = measured.get((n, int(segment[0])), "")
  if rec["measured"] and not path:
    raise ValueError(f"{n} 缺少从图像行 {segment[0]} 开始的实测关节标签")
  result = subprocess.run(
    [
      (ROOT / "specialist_sim/.venv/bin/python")
      if __package__
      else os.environ.get("SPECIALIST_IK_PYTHON", sys.executable),
      Path(__file__).with_name(
        "joints.py" if __package__ else "training_export_joints.py"
      ),
      source,
      json.dumps(calibration),
      path,
      dest,
    ],
    capture_output=True,
    text=True,
  )
  if result.returncode:
    detail = (result.stderr.strip().splitlines() or [f"退出码 {result.returncode}"])[-1]
    raise ValueError(f"试次 {n}，图像行 {segment[0]} 的关节标签失败：{detail}")
  return np.load(dest)


def read_segment_joints(
  cache, stage, cfg, flange, calibration, measured, ep, times, rows, pos, rot
):
  key = (ep["episode_index"], cfg["calibration"], cfg["measured"])
  if key not in cache:
    with tempfile.TemporaryDirectory(dir=stage) as tmp:
      cache[key] = read_joints(
        Path(tmp),
        cfg,
        ep["trial"],
        ep,
        times,
        rows,
        pos,
        rot,
        flange,
        calibration,
        measured,
      )
  return cache[key]


def make_training(stage, destination, opts, names, progress, source, source_data):
  info, episodes = source_data
  parts = {ep["trial"]: ep["split"] for ep in episodes}
  outputs, cache = {}, {}
  for recipe in opts["recipes"]:
    if recipe.get("fov_deg") is not None:
      calibrated_video.preflight(info, episodes, settings.image_spec(recipe))
  for i, (recipe, name) in enumerate(zip(opts["recipes"], names, strict=True), 1):
    subdir = name if len(names) > 1 else "."
    cfg = dict(recipe, history_steps=history_steps(recipe))
    calibration = (
      json.loads(Path(cfg["calibration"]).read_text())
      if needs_joints(cfg) or cfg["action"] == "base_delta"
      else {}
    )
    base = (
      transform(calibration["base_from_world_xyz_xyzw"])
      if cfg["action"] == "base_delta"
      else None
    )
    metadata = dict(
      source_mother=source.name,
      calibration=calibration,
      repo_id=f"{info['task_name']}_{destination.name}"
      + (f"_{i:02d}" if len(names) > 1 else ""),
    )
    joint_reader = None
    if needs_joints(cfg):
      flange = transform(info["flange_to_tcp_xyz_xyzw"])
      measured = measured_index(cfg["measured"]) if cfg["measured"] else {}
      metadata.update(
        joint_unit="rad",
        joint_names=[f"fr3_joint{j}" for j in range(1, 8)],
        joint_source=cfg["measured"] or "continuous_ik",
      )
      if cfg["action"] == "joint_velocity":
        metadata["joint_velocity_unit"] = "rad/s"

      joint_reader = partial(
        read_segment_joints, cache, stage, cfg, flange, calibration, measured
      )

    outputs[subdir] = build(
      source,
      stage / subdir,
      destination / subdir,
      cfg,
      cfg.get("fps", VIDEO_HZ),
      source_data=source_data,
      progress=partial(progress, f"导出训练数据 {i}/{len(names)}"),
      base=base,
      joint_reader=joint_reader,
      metadata=metadata,
      frames=is_frames(cfg),
    )
  (stage / "export.json").write_text(
    json.dumps(
      dict(settings=opts, split=parts, outputs=outputs), indent=2, ensure_ascii=False
    )
  )
  return outputs, len(episodes)


def corner_warnings(source, recipes):
  warnings = {}
  for index, recipe in enumerate(recipes):
    if recipe.get("fov_deg") is not None:
      warning = calibrated_video.corner_warning(*source, settings.image_spec(recipe))
      if warning:
        warnings[index] = warning
  return warnings


class ExportCancelled(ValueError):
  """The operator declined before any output was created."""


def confirm_corners(source, recipes, accept):
  warnings = corner_warnings(source, recipes)
  for index, warning in warnings.items():
    recipe = recipes[index]
    while warning:
      print(f"配置 {index + 1} · {recipe['preset']} · {warning}", file=sys.stderr)
      if accept:
        print("已通过 --allow-black-corners 接受黑角。", file=sys.stderr)
        recipe["allow_black_corners"] = True
        break
      if not sys.stdin.isatty():
        raise ValueError(
          "非交互式导出请调小 --fov-deg，或显式传入 --allow-black-corners 接受黑角。"
        )
      print(
        "输入 y 接受黑角，输入新的 HFOV 角度重新检查，或回车取消导出：",
        file=sys.stderr,
        end="",
        flush=True,
      )
      answer = sys.stdin.readline().strip().lower()
      if answer in {"y", "yes"}:
        recipe["allow_black_corners"] = True
        break
      if answer in {"", "n", "no", "q"}:
        raise ExportCancelled("已取消导出，未写入训练集。")
      try:
        candidate = dict(recipe, fov_deg=float(answer))
        warning = calibrated_video.corner_warning(
          *source, settings.image_spec(candidate)
        )
      except ValueError as exc:
        print(f"无法使用此角度。{exc}", file=sys.stderr)
        continue
      recipe.update(candidate)


def main():
  p = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
  p.add_argument("--output", type=Path, required=True)
  p.add_argument(
    "--config", type=Path, action="append", help="Repeat for a batch export"
  )
  p.add_argument("--preset", choices=settings.PRESETS)
  p.add_argument("--vicon-filter", choices=vicon_quality.FILTERS, default="all")
  p.add_argument("--fps", type=int, choices=TRAINING_FPS)
  p.add_argument("--chunk-size", dest="horizon", type=int)
  p.add_argument("--history-steps", type=int)
  p.add_argument(
    "--state",
    dest="states",
    type=lambda s: (
      [] if s == recipe_yaml.EMPTY_STATE else [k.strip() for k in s.split(",")]
    ),
  )
  p.add_argument("--action", choices=settings.ACTIONS)
  p.add_argument("--fov-deg", type=float)
  p.add_argument(
    "--allow-black-corners",
    action="store_true",
    help="本次导出明确接受所有配置的鱼眼黑角，仍校验原图边界与标定",
  )
  p.add_argument("--output-size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"))
  p.add_argument("--offset-x", type=float)
  p.add_argument("--offset-y", type=float)
  p.add_argument("--calibration")
  p.add_argument("--measured")
  args = vars(p.parse_args())
  root = Path(__file__).resolve().parents[2 if __package__ else 1]
  output = args.pop("output").expanduser()
  dest = output.resolve()
  if os.path.lexists(output) or dest.is_relative_to(root):
    p.error("Choose a new output directory outside the meta dataset")
  configs = args.pop("config", [None])
  accept = args.pop("allow_black_corners", False)
  if "output_size" in args:
    args["width"], args["height"] = args.pop("output_size")
  try:
    key = args.pop("vicon_filter")
    source = vicon_quality.filter_episodes(load_source(root), key)
    opts = dict(
      vicon_filter=key,
      recipes=[recipe_yaml.load(path, args) for path in configs],
      require_fov=bool(
        configs[0] or args.keys() & {"fov_deg", "width", "offset_x", "offset_y"}
      ),
    )
    opts["recipes"] = source_recipes(opts, source[0])
    confirm_corners(source, opts["recipes"], accept)
    for recipe in opts["recipes"]:
      if notice := settings.size_notice(recipe):
        print(notice, file=sys.stderr)
    _, names = settings.export_layout(dest.parent, opts["recipes"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".windows_") as tmp:
      stage = Path(tmp) / "dataset"
      stage.mkdir()
      result, _ = make_training(stage, dest, opts, names, lambda *_: None, root, source)
      if os.path.lexists(dest):
        raise FileExistsError(dest)
      stage.rename(dest)
    print(dest, json.dumps(result, ensure_ascii=False))
  except ExportCancelled as exc:
    p.exit(1, f"{exc}\n")
  except (OSError, TypeError, KeyError, ValueError) as exc:
    p.error(str(exc))


if __name__ == "__main__":
  main()

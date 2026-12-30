"""Prepare full-resolution wrist states before publishing any Meta episodes."""

import fcntl
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from specialist_dataset import schema
from specialist_dataset.read import Recording

from scripts.dataset_layout import DatasetLayout
from scripts.match_estimate import recording as check_session
from scripts.process_workbench.core.paths import SCRIPTS

from ..vision.image_config import CHANNELS, CURRENT, LEGACY, ONLINE, SD57, STATE_HZ

IMAGE = schema.state_image("right")
BLOB = schema.selector(IMAGE, "EncodedImage:blob")
POSE = schema.state_pose("right")
OPENING = schema.state_opening("right")
TRAJECTORY = (
  (POSE, schema.POSE_TRANSLATION, 3),
  (POSE, schema.POSE_QUATERNION, 4),
  (OPENING, schema.SCALARS, 1),
)
PROVENANCE = (
  "converted_at",
  "estimated_at",
  "urdf_sha",
  "side",
  "mask_radius",
  "state_boundary",
  "margin",
)
POSE_ATOL = 1e-7
WINDOW_ATOL_S = 1e-9
AUDIO = "audio"


def bounds(row):
  return np.array([float(row["state_start_s"]), float(row["state_end_s"])])


def image_times(recording, *, check_size=False, fmt=CURRENT):
  table = recording.series("/" + IMAGE)
  table = table.filter(table[BLOB].is_valid())
  if check_size:
    for i, blob in enumerate(table[BLOB]):
      # Check each JPEG header before the video encoder can resize any frame.
      with Image.open(io.BytesIO(blob.values[0].values.to_numpy().tobytes())) as img:
        if img.size != (fmt.size, fmt.size) or len(img.getbands()) != CHANNELS:
          raise ValueError(
            f"图像行 {i} 尺寸 {img.size}，模式 {img.mode}，预期 {fmt.shape}"
          )
  return recording.seconds(table)


def layer(fmt):
  return schema.state_layer(fmt.scale, STATE_HZ)


def inspect_state(path, row, fmt):
  check_session(path, Path(row["state_rrd"]).stem)
  with Recording(path) as rec:
    return inspect_recording(rec, row, fmt)


def inspect_recording(rec, row, fmt):
  path = rec.path
  account = rec.property(schema.STATE)
  native = SD57 if fmt == ONLINE and path.parent.name == layer(SD57) else fmt
  expected = dict(
    config=layer(native),
    scale=native.scale,
    f_row=STATE_HZ,
    state_boundary=row["state_boundary"],
  )
  for key, value in expected.items():
    if account.get(key) != [value]:
      raise ValueError(f"state 配置不符：{key}，{path}")
  times = image_times(rec, check_size=fmt != LEGACY, fmt=fmt)
  if not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
    raise ValueError(f"曝光时间无效：{path}")
  pose_t, xyz = rec.values(*TRAJECTORY[0])
  if (
    not len(pose_t)
    or np.any(np.diff(pose_t) <= 0)
    or not np.allclose(pose_t[[0, -1]], bounds(row), rtol=0, atol=WINDOW_ATOL_S)
  ):
    raise ValueError(f"state 时间窗与重建清单不一致：{path}")
  values = [xyz]
  for field in TRAJECTORY[1:2] if fmt == ONLINE else TRAJECTORY[1:]:
    t, data = rec.values(*field)
    if not np.array_equal(t, pose_t):
      raise ValueError(f"位姿与开度时间轴不一致：{path}")
    values.append(data)
  trajectory = np.column_stack(values)
  if not np.isfinite(trajectory).all():
    raise ValueError(f"state 位姿或开度无效：{path}")
  return account, times, pose_t, trajectory


def check_alignment(original, upgraded):
  old, times, pose_t, values = original
  new, new_times, new_pose_t, new_values = upgraded
  fields = PROVENANCE
  if old["state_boundary"] == [AUDIO]:
    fields += ("marker_start_s", "marker_end_s")
  for key in fields:
    if key not in old or old[key] != new.get(key):
      raise ValueError(f"新旧 state 来源不一致：{key}")
  if not np.array_equal(times, new_times) or not np.array_equal(pose_t, new_pose_t):
    raise ValueError("新旧 state 的曝光或位姿时间轴不一致")
  if values.shape != new_values.shape or not np.allclose(
    values, new_values, rtol=0, atol=POSE_ATOL
  ):
    raise ValueError("新旧 state 位姿或开度不一致")


def generate(layout, row, account, stage):
  estimate = Path(row["estimate"])
  folder = estimate.parent.parent
  base = folder / "base" / estimate.name
  if estimate.name != Path(row["state_rrd"]).name:
    raise ValueError("estimate 和 state 会话不一致")
  for path in (estimate, base):
    if not path.is_file():
      raise ValueError(f"缺少 {path}")
    check_session(path, estimate.stem)
  command = [
    sys.executable,
    SCRIPTS / "state.py",
    "--base",
    base,
    "--estimate",
    estimate,
    "--scale",
    str(CURRENT.scale),
    "--output-dir",
    stage,
  ]
  if row["state_boundary"] == AUDIO:
    if "trial_manifest" in account:
      manifest = Path(account["trial_manifest"][0])
      if json.loads(manifest.read_text())["trial"] != row["trial"]:
        raise ValueError(f"音频清单与试次不符：{manifest}")
      command.extend(["--trial-manifest", manifest])
    else:
      raw = layout.raw / folder.name
      masters = list(raw.glob("*_00_*.insv"))
      if len(masters) != 1 or account.get("audio_source") != [masters[0].name]:
        raise ValueError(f"缺少唯一且匹配的音频原片：{raw}")
      command.extend(["--audio-source", masters[0]])
  env = dict(
    os.environ,
    CUDA_VISIBLE_DEVICES="",
    TMPDIR=str(stage),
    PATH=str(SCRIPTS.parent / "tools/ffmpeg/bin") + os.pathsep + os.environ["PATH"],
  )
  result = subprocess.run(command, capture_output=True, text=True, env=env)
  if result.returncode:
    detail = (result.stderr or result.stdout).strip().splitlines()
    raise ValueError(detail[-1] if detail else f"state.py 退出码 {result.returncode}")
  return stage / layer(CURRENT) / estimate.name


def prepare_one(layout, row):
  source = Path(row["state_rrd"])
  if row.get("state_boundary") == "online":
    inspect_state(source, row, ONLINE)
    return source
  target = source.parent.parent / layer(CURRENT) / source.name
  if source == target:
    inspect_state(source, row, CURRENT)
    return target
  if source.parent.name != layer(LEGACY):
    raise ValueError(f"无法识别的 state 目录：{source}")
  original = inspect_state(source, row, LEGACY)
  if target.is_file():
    check_alignment(original, inspect_state(target, row, CURRENT))
    return target

  # Validate before publication. Interrupted writers can never publish a partial RRD.
  root = target.parent.parent
  with tempfile.TemporaryDirectory(dir=root, prefix=".upgrade_") as tmp:
    built = generate(layout, row, original[0], Path(tmp))
    check_alignment(original, inspect_state(built, row, CURRENT))
    fd = os.open(root, os.O_RDONLY)
    try:
      fcntl.flock(fd, fcntl.LOCK_EX)
      target.parent.mkdir(exist_ok=True)
      try:
        target.hardlink_to(built)
      except FileExistsError:
        check_alignment(original, inspect_state(target, row, CURRENT))
    finally:
      os.close(fd)
  return target


def prepare_images(ds, kept, progress):
  layout = DatasetLayout(ds, "single")
  images = {}
  for i, (trial, row) in enumerate(kept.items()):
    fmt = ONLINE if row.get("state_boundary") == "online" else CURRENT
    progress(f"检查或生成 {fmt.label} state", trial, i, len(kept))
    try:
      images[trial] = prepare_one(layout, row)
    except Exception as exc:
      raise ValueError(f"试次 {trial} 的 {fmt.label} state 准备失败：{exc}") from exc
  return images


class ExportRecording(Recording):
  """Reuse the same Arrow tables for checks, interpolation and all video segments."""

  def __init__(self, path):
    super().__init__(path)
    self._tables = {}

  def series(self, contents):
    if not isinstance(contents, str):
      return super().series(contents)
    if contents not in self._tables:
      self._tables[contents] = super().series(contents)
    return self._tables[contents]

  def __exit__(self, *exc):
    self._tables.clear()
    super().__exit__(*exc)

  def checked_times(self, row, fmt):
    try:
      check_session(self.path, Path(row["state_rrd"]).stem)
      return inspect_recording(self, row, fmt)[1]
    except Exception as exc:
      raise ValueError(
        f"试次 {row['trial']} 的 {fmt.label} state 检查失败：{exc}"
      ) from exc

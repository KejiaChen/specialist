"""Build a self-contained sensor snapshot and join state exposures to the capture clock."""

import json
import shutil
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from specialist_dataset import schema

from ..ingestion.online_archive import RAW
from ..reconstruction.base import SENSORS, column, read_clip, rows
from ..reconstruction.timing import TABLES, timing_folder
from ..tactile import xense_reference
from ..tactile.alignment import causal_columns
from ..vision.image_config import SD57_MODE


def intervals(times, valid):
  """Inclusive runs of valid samples, expressed in Pi nanoseconds."""
  edges = np.diff(np.r_[False, valid, False].astype(int))
  return [
    [int(times[i]), int(times[j - 1])]
    for i, j in zip(
      np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True
    )
  ]


def exposure_indices(times, origin, exposures):
  ns = np.rint(times * 1e9).astype(np.int64) + origin
  index = np.searchsorted(exposures, ns)
  if np.any(index >= len(exposures)) or not np.array_equal(exposures[index], ns):
    raise ValueError("state 曝光时刻与原始 X3 不匹配")
  return index


def sample(recording, times, tag_tcp):
  pose = schema.state_pose("right")
  t, xyz = recording.values(pose, schema.POSE_TRANSLATION, 3)
  qt, xyzw = recording.values(pose, schema.POSE_QUATERNION, 4)
  if not np.array_equal(t, qt):
    raise ValueError("位姿时间轴不匹配")
  matrix = np.tile(np.eye(4), (len(times), 1, 1))
  matrix[:, :3, 3] = np.column_stack([np.interp(times, t, axis) for axis in xyz.T])
  matrix[:, :3, :3] = Slerp(t, Rotation.from_quat(xyzw))(times).as_matrix()
  tcp = matrix @ tag_tcp
  # Interpolating a dense lattice containing NaNs preserves gaps, including
  # completely missing visual widths, independently of the pose.
  width = np.full(len(t), np.nan)
  opening = schema.state_opening("right")
  if opening in recording.entity_paths():
    ot, values = recording.values(opening, schema.SCALARS, 1)
    idx = np.searchsorted(t, ot)
    if (
      np.any(idx >= len(t))
      or not np.array_equal(t[idx], ot)
      or not np.all((values >= 0) & (values <= 1))
    ):
      raise ValueError("视觉开度时间轴或范围异常")
    width[idx] = values[:, 0]
  return np.column_stack(
    (tcp[:, :3, 3], tcp[:, :3, 0], tcp[:, :3, 1], np.interp(times, t, width))
  )


def sensors(root, ds, row, trial, times, tcp, archived, *, copy=shutil.copyfile):
  version = Path(row["state_rrd"]).parents[1]
  manifest = json.loads((version / "online.json").read_text())
  marker = json.loads((version / "complete.json").read_text())
  if (
    marker["key"] != row["online_key"]
    or manifest["session_id"] != Path(row["state_rrd"]).stem
  ):
    raise ValueError("重建版本与在线清单不符")
  if any(
    manifest[key] != archived[key]
    for key in ("batch", "clip", "trial", "start_ns", "stop_ns")
  ):
    raise ValueError("在线重建来源与归档不符")
  clip = ds / RAW / archived["batch"] / archived["clip"]
  timing = timing_folder(ds, archived)
  # Audit the original nearest matches and select causal frames from the same rows.
  tactile_rows = {s: rows(clip / f"tactile_{s}/frames.csv") for s in SENSORS}
  window, matches, ns, params = read_clip(
    clip, timing=timing, tactile_rows=tactile_rows
  )
  if (
    ns.tolist() != manifest["exposure_center_pi_ns"]
    or column(matches, "frame").tolist() != manifest["source_frames"]
  ):
    raise ValueError("在线重建原帧号或曝光已变化")
  idx = exposure_indices(times, manifest["origin_pi_ns"], ns)
  columns = dict(
    x3_frame=column(matches, "frame")[idx],
    exposure_center_pi_ns=ns[idx],
    exposure_ms=column(matches, "exposure_ms", float)[idx],
    pose_valid=np.isfinite(tcp[:, :9]).all(axis=1),
    visual_opening_valid=np.isfinite(tcp[:, 9]),
  )
  dest = root / "sensors" / trial
  dest.mkdir(parents=True)
  snapshot_xense(clip, dest, window, copy=copy)
  shutil.copyfile(version / "online.json", dest / "online.json")
  files = [
    "window.json",
    "x3/time_anchor.json" if window.get("mode") == SD57_MODE else "center_sync.json",
    "center_matches.csv",
    "encoder.csv",
    "encoder_matches.csv",
    "x3/video_imu.csv",
    "x3/exposures.csv",
    "x3/frames.csv",
  ]
  for sensor in SENSORS:
    files.extend(
      f"tactile_{sensor}/{name}"
      for name in ("samples.mjpg", "frames.csv", "exposure.csv")
    )
  columns.update(
    causal_columns(
      clip,
      SENSORS,
      ns[idx],
      window,
      params["tactile_center_add_ns"],
      tactile_rows=tactile_rows,
    )
  )
  for file in files:
    (dest / file).parent.mkdir(exist_ok=True)
    if file in TABLES and timing != clip:
      # Recomputed timing tables have independent checksums, not the raw digests.
      shutil.copyfile(timing / file, dest / file)
    else:
      copy(clip / file, dest / file)
  enc = rows(dest / "encoder.csv")
  enc_ns = column(enc, "t_mid_ns")
  usable = (
    (column(enc, "usable") == 1)
    & (enc_ns >= window["start_ns"])
    & (enc_ns < window["stop_ns"])
  )
  validity = dict(
    pose=intervals(ns[idx], columns["pose_valid"]),
    visual_opening=intervals(ns[idx], columns["visual_opening_valid"]),
    encoder_raw=intervals(enc_ns, usable),
    tactile_center_add_ns=params["tactile_center_add_ns"],
  )
  (dest / "validity_pi_ns.json").write_text(json.dumps(validity, indent=2))
  return columns


def snapshot_xense(clip, dest, window, *, copy=shutil.copyfile):
  """Validate the exported copies and describe only identities proven by the clip."""
  capture = "x3/capture.json"
  zero = "zero.bin"
  info = dict(capture=None, zero=None, sensors={})
  timing = {}
  if (clip / capture).exists():
    (dest / "x3").mkdir(exist_ok=True)
    copy(clip / capture, dest / capture)
    record = json.loads((dest / capture).read_bytes())
    if not isinstance(record, dict) or any(
      record.get(k) != window[k] for k in ("start_ns", "stop_ns")
    ):
      raise ValueError(f"{clip} capture.json 与采集窗口不符")
    timing = record.get("timing", {})
    if not isinstance(timing, dict):
      raise ValueError(f"{clip} capture.json 采集时序格式错误")
    info["capture"] = capture
  if (clip / zero).exists():
    if window.get("mode") == SD57_MODE and not info["capture"]:
      raise ValueError(f"{clip} 5.7K 片段有空载参考但缺少 x3/capture.json")
    copy(clip / zero, dest / zero)
    meta, images = xense_reference.read_zero(dest / zero)
    if (
      meta.get("session", clip.parent.name) != clip.parent.name
      or timing.get("zero_version", meta["version"]) != meta["version"]
      or timing.get("zero_ns", meta["stamp"]) != meta["stamp"]
    ):
      raise ValueError(f"{clip} zero.bin 与采集批次、零点版本或时间不符")
    devices = {
      serial[-4:]: dict(model=xense_reference.MODEL, serial_number=serial)
      for serial in meta["serials"]
    }
    if devices.keys() != set(SENSORS):
      raise ValueError(f"{clip} zero.bin 序列号与触觉通道不符")
    info.update(
      zero=zero,
      zero_version=meta["version"],
      zero_ns=meta["stamp"],
      sensors=devices,
      raw_shape=list(next(iter(images.values())).shape),
      raw_format="BGR8",
    )
  elif "zero_version" in timing or "zero_ns" in timing:
    raise ValueError(f"{clip} capture.json 声明了空载参考，但缺少 zero.bin")
  (dest / "xense.json").write_text(json.dumps(info, indent=2) + "\n")


def xense_info(root, episodes):
  """Keep the common model/serial map compact, including mixed or legacy batches."""
  trials = sorted({e["trial"] for e in episodes})
  devices = {
    trial: json.loads((root / "sensors" / trial / "xense.json").read_text())["sensors"]
    for trial in trials
  }
  first = devices[trials[0]]
  result = dict(
    metadata="xense.json", missing_zero_trials=[t for t in trials if not devices[t]]
  )
  if all(d == first for d in devices.values()):
    result["sensors"] = first
  else:
    result["by_trial"] = devices
  return result

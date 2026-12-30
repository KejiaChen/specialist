"""Create synchronized Specialist base layers from archived USB or dual-INSV X3 clips."""

import csv
import json
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import rerun as rr
from rerun.chunk import Chunk
from specialist_dataset import schema

from specialist.loader.audio_sync import resolve_ffmpeg
from specialist.loader.parse_insv import InsvData, load_insv
from specialist.record.base import (
  calibration_chunks,
  capture_chunk,
  exposure_chunks,
  imu_chunks,
  write_base_recording,
)
from specialist.record.video import normalize_h264, video_chunks

from ..core.paths import CONFIGS
from ..vision.image_config import SD57_MODE

PROFILE = CONFIGS / "x3_usb4k.json"
SENSORS = ("0013", "0014")


def rows(path):
  with path.open(encoding="utf-8-sig", newline="") as f:
    return list(csv.DictReader(f))


def column(data, key, kind=int):
  return np.array([kind(r[key]) for r in data])


def read_clip(clip, *, timing=None, tactile_rows=None):
  timing = timing or clip
  w = json.loads((timing / "window.json").read_text())
  start, stop = w["start_ns"], w["stop_ns"]
  span = w["streams"]["x3"]
  matches = rows(timing / "center_matches.csv")
  sd57 = w.get("mode") == SD57_MODE
  # SD57 stores only valid matches with the original, nonzero frame IDs.
  # USB stores a row for every buffered frame, including the pre-roll.
  if not sd57:
    matches = matches[span["first_frame"] : span["last_frame"] + 1]
  times = column(matches, "exposure_center_pi_ns")
  if (
    not w["ok"]
    or len(times) < 2
    or len(times) != span["frames"]
    or not np.all(np.diff(times) > 0)
    or not (start <= times[0] < times[-1] < stop)
    or not np.array_equal(
      column(matches, "frame"), np.arange(span["first_frame"], span["last_frame"] + 1)
    )
    or not np.all(column(matches, "valid") == 1)
  ):
    raise ValueError("X3 原帧号或有效曝光窗口异常")
  if sd57:
    params = w["sd_imu"]["calibration"]
    exposures = rows(timing / "x3/frames.csv")
    all_times = column(exposures, "exposure_center_pi_ns")
    if (
      params["mode"] != SD57_MODE
      or not np.array_equal(column(exposures, "frame"), np.arange(len(exposures)))
      or np.any(np.diff(all_times) <= 0)
      or not np.array_equal(
        np.flatnonzero((all_times >= start) & (all_times < stop)),
        column(matches, "frame"),
      )
      or not np.array_equal(all_times[column(matches, "frame")], times)
    ):
      raise ValueError("5.7K 原片帧表与有效时间窗不一致")
    for row in matches:
      row["exposure_ms"] = float(exposures[int(row["frame"])]["duration_s"]) * 1000
    for sensor in SENSORS:
      tactile = (
        tactile_rows[sensor]
        if tactile_rows is not None
        else rows(clip / f"tactile_{sensor}/frames.csv")
      )
      indices = column(matches, f"frame_{sensor}")
      if np.any(indices < 0) or np.any(indices >= len(tactile)):
        raise ValueError(f"触觉 {sensor} 帧索引越界")
      centers = column(tactile, "pi_ns")[indices] + params["tactile_center_add_ns"]
      if not np.allclose(
        (centers - times) / 1e6,
        column(matches, f"delta_ms_{sensor}", float),
        atol=1e-6,
        rtol=0,
      ):
        raise ValueError(f"触觉 {sensor} 时间戳与匹配表不一致")
      for row, center in zip(matches, centers, strict=True):
        row[f"center_pi_ns_{sensor}"] = int(center)
  else:
    params = json.loads((clip / "center_sync.json").read_text())["parameters"]
  return w, matches, times, params


def timed_video(mp4, lens, ns, fps=30):
  # The MP4 is only a packet carrier. Restore measured exposure times even for
  # keyframe-only chunks, using the uncropped frame clock stored in the manifest.
  def retime(chunk):
    if chunk.is_static or schema.TIMELINE not in chunk.timeline_names:
      return [chunk]
    batch = chunk.to_record_batch()
    ti = batch.schema.get_field_index(schema.TIMELINE)
    idx = np.rint(np.array([v.value for v in batch.column(ti)]) * fps / 1e9).astype(int)
    if np.any(idx < 0) or np.any(idx >= len(ns)):
      raise ValueError("X3 视频帧号超出帧表")
    batch = batch.set_column(
      ti, batch.schema.field(ti), pa.array(ns[idx], type=pa.duration("ns"))
    )
    return Chunk.from_record_batch(
      batch,
      index=[schema.TIMELINE, schema.KEYFRAME_TIMELINE],
      entity_path=chunk.entity_path,
    )

  return video_chunks(mp4, schema.video("cam00", lens), 0, (0, len(ns) / fps)).flat_map(
    retime
  )


def tactile_chunks(clip, sensor, params, start, stop, origin):
  folder = clip / f"tactile_{sensor}"
  data = rows(folder / "frames.csv")
  times = column(data, "pi_ns") + params["tactile_center_add_ns"]
  if np.any(np.diff(times) <= 0) or not np.array_equal(
    column(data, "frame"), np.arange(len(data))
  ):
    raise ValueError(f"{sensor} 触觉时间戳或帧号异常")
  valid = np.flatnonzero((times >= start) & (times < stop))
  if not len(valid):
    raise ValueError(f"{sensor} 无有效触觉帧")
  with (folder / "samples.mjpg").open("rb") as f:
    for i in range(0, len(valid), 32):
      indices = valid[i : i + 32]
      blobs = []
      for j in indices:
        r = data[j]
        f.seek(int(r["offset"]))
        blob = f.read(int(r["bytes"]))
        if len(blob) != int(r["bytes"]) or not blob.startswith(b"\xff\xd8"):
          raise ValueError(f"{sensor} 触觉图像索引异常 {j}")
        blobs.append(blob)
      ns = times[indices] - origin
      yield Chunk.from_columns(
        f"tactile/{sensor}",
        indexes=[
          rr.TimeColumn(schema.TIMELINE, duration=ns.astype("timedelta64[ns]")),
          rr.TimeColumn(
            schema.KEYFRAME_TIMELINE,
            sequence=schema.keyframe_index(
              np.rint(ns * 30 / 1e9).astype(int), schema.keyframe_stride(30)
            ),
          ),
        ],
        columns=[
          *rr.EncodedImage.columns(blob=blobs, media_type=["image/jpeg"] * len(blobs)),
          *rr.AnyValues.columns(source_frame=indices),
        ],
      )


def sd57_inputs(clip, w, *, timing=None):
  """Keep both 2880px lenses and pre-roll. Use the Pi clock for all samples."""
  x3 = clip / "x3"
  lenses = w["lenses"]
  if len(lenses) != 2 or any(
    Path(lens["path"]).name != lens["path"]
    or lens["width"] != 2880
    or lens["height"] != 2880
    or lens["codec"] != "h264"
    or not 29.9 <= lens["fps"] <= 30.1
    for lens in lenses
  ):
    raise ValueError("无效的 X3 5.7K 双镜头清单")
  front, rear = [lens["path"] for lens in lenses]
  if "_00_" not in front or front.replace("_00_", "_10_") != rear:
    raise ValueError("5.7K 前后镜头配对错误")
  tables = (timing or clip) / "x3"
  frames = rows(tables / "frames.csv")
  if sorted(lens["packets"] - len(frames) for lens in lenses) not in ([0, 0], [0, 1]):
    raise ValueError("5.7K 双镜头共同帧数不符")
  times = column(frames, "exposure_center_pi_ns")
  origin = int(times[0])
  ns = times - origin
  parsed = load_insv(x3 / front)
  serial = (x3 / "camera_serial.txt").read_text().strip()
  if not serial or parsed.capture["serial_number"] != serial:
    raise ValueError("X3 序列号与原片不符")
  # Preserve the native parser's axis conversion, calibration and SI units.
  # Only replace sample timestamps, after verifying the two IMU row sequences.
  raw = rows(tables / "imu_aligned.csv")
  t = column(raw, "pi_ns")
  sd = column(raw, "sd_us")
  if (
    not len(t)
    or len(t) != len(parsed.imu_timestamps)
    or not np.array_equal(column(raw, "index"), np.arange(len(t)))
    or not np.array_equal(
      np.rint((parsed.imu_timestamps - parsed.imu_timestamps[0]) * 1e6).astype(
        np.int64
      ),
      sd - sd[0],
    )
    or np.any(np.diff(t) <= 0)
    or t[0] > origin
    or t[-1] < times[-1]
  ):
    raise ValueError("5.7K 原片 IMU 与树莓派时间表不一致")
  insv = replace(
    parsed,
    imu_timestamps=(t - origin) * 1e-9,
    exposure_timestamps=ns * 1e-9,
    exposure_durations=column(frames, "duration_s", float),
    ae_timestamps=np.empty(0),
    ae_stats={},
    capture=dict(parsed.capture, online=True, origin_pi_ns=origin),
  )
  return insv, origin, ns


def convert(clip, output, trial, profile=PROFILE, *, timing=None):
  w, matches, times, params = read_clip(clip, timing=timing)
  start, stop = w["start_ns"], w["stop_ns"]
  x3 = clip / "x3"
  sd57 = w.get("mode") == SD57_MODE
  if sd57:
    insv, origin, ns = sd57_inputs(clip, w, timing=timing)
  else:
    cfg = json.loads(profile.read_text())
    origin = int(times[0])
    ns = times - origin
    insv = usb_inputs(x3, cfg, matches, times, params, origin, ns)
  serial = insv.capture["serial_number"]
  session = f"{clip.parent.name}_{clip.name}_{serial}"
  dest = output / "base" / f"{session}.rrd"
  dest.parent.mkdir(parents=True, exist_ok=True)
  chunks = calibration_chunks("cam00", insv)
  chunks.append(capture_chunk("cam00", insv, session, 0, float("inf")))
  bounds = (
    (-0.1, ns[-1] * 1e-9 + 0.1)
    if sd57
    else ((start - origin) * 1e-9 - 0.1, (stop - origin) * 1e-9 + 0.1)
  )
  chunks.extend(imu_chunks("cam00", insv, 0, bounds))
  chunks.extend(exposure_chunks("cam00", insv, 0, bounds))
  chunks.append(
    Chunk.from_columns(
      "online/x3",
      indexes=[
        rr.TimeColumn(
          schema.TIMELINE, duration=(times - origin).astype("timedelta64[ns]")
        )
      ],
      columns=rr.AnyValues.columns(
        source_frame=column(matches, "frame"), exposure_pi_ns=times
      ),
    )
  )
  for sensor in SENSORS:
    chunks.extend(tactile_chunks(clip, sensor, params, start, stop, origin))
  first = int(matches[0]["frame"])
  with tempfile.TemporaryDirectory(dir=output) as td:
    if sd57:
      streams = []
      for lens, source in zip(("front", "rear"), w["lenses"], strict=True):
        mp4 = normalize_h264(
          x3 / source["path"], Path(td) / f"{lens}.mp4", frame_count=len(ns)
        )
        streams.append(timed_video(mp4, lens, ns, source["fps"]))
    else:
      command = [resolve_ffmpeg(), "-loglevel", "error", "-i", str(x3 / "video.h264")]
      streams = []
      for lens in schema.LENSES:
        mp4 = Path(td) / f"{lens}.mp4"
        x, y, width, height = cfg["usb"][lens]["crop_xywh"]
        vf = f"trim=start_frame={first}:end_frame={first + len(ns)},crop={width}:{height}:{x}:{y},setpts=N/(30*TB)"
        command += [
          "-map",
          "0:v:0",
          "-vf",
          vf,
          "-r",
          "30",
          "-frames:v",
          str(len(ns)),
          "-c:v",
          "libx264",
          "-preset",
          "veryfast",
          "-crf",
          "14",
          "-bf",
          "0",
          "-g",
          "15",
          "-threads",
          "6",
          str(mp4),
        ]
      subprocess.run(command, check=True)
      for lens in schema.LENSES:
        streams.append(timed_video(Path(td) / f"{lens}.mp4", lens, ns))
    write_base_recording(dest, session, streams, chunks)
  from specialist.record.session import SessionRecording

  base = SessionRecording(dest)
  try:
    for lens in schema.LENSES:
      measured = base.lens_times("cam00", lens)
      if not np.array_equal(np.rint(measured * 1e9).astype(np.int64), ns):
        raise ValueError(f"{lens} 转换后帧时刻不符")
  finally:
    base.close()
  manifest = dict(
    status="ready",
    session_id=session,
    trial=trial,
    online=True,
    batch=clip.parent.name,
    clip=clip.name,
    origin_pi_ns=origin,
    start_ns=start,
    stop_ns=stop,
    task_window_s=[(start - origin) * 1e-9 if sd57 else 0, (stop - origin) * 1e-9],
    mode=w.get("mode", "usb4k"),
    source_frames=column(matches, "frame").tolist(),
    exposure_center_pi_ns=times.tolist(),
  )
  (output / "online.json").write_text(json.dumps(manifest, indent=2))
  return dest


def usb_inputs(x3, cfg, matches, times, params, origin, ns):
  raw = rows(x3 / "imu_aligned.csv")
  t = column(raw, "pi_ns")
  if np.any(np.diff(t) <= 0) or t[0] > origin or t[-1] < times[-1]:
    raise ValueError("SD IMU 未覆盖视频或时间倒序")
  rot = np.array(cfg["imu_row_rotation"])
  if not np.allclose(rot.T @ rot, np.eye(3), atol=1e-8) or np.linalg.det(rot) < 0:
    raise ValueError("无效 IMU 坐标转换")

  def vector(keys):
    return np.column_stack([column(raw, k, float) for k in keys]) @ rot

  # pi_ns already includes the calibrated SD-to-visual offset. Apply it once.
  return InsvData(
    imu_timestamps=(t - origin) * 1e-9,
    gyro=np.deg2rad(vector(["gx_deg_s", "gy_deg_s", "gz_deg_s"])),
    accel=vector(["ax_g", "ay_g", "az_g"]) * 9.80665,
    rolling_shutter_readout=params["x3_readout_ms"] * 1e-3,
    offset_v3=np.array(cfg["offset_v3"]),
    gyro_calib_numbers=np.array(cfg["gyro_calib"]),
    capture=dict(
      serial_number=cfg["serial"],
      camera_type="Insta360 X3",
      fw_version=cfg["firmware"],
      online=True,
      origin_pi_ns=origin,
    ),
    exposure_timestamps=ns * 1e-9,
    exposure_durations=column(matches, "exposure_ms", float) * 1e-3,
    ae_timestamps=np.empty(0),
    ae_stats={},
  )

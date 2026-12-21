"""Archive original X3 volumes, reconcile markers, and publish per-trial base recordings."""

import bisect
import hashlib
import math
import os
import re
import shutil
import statistics
import subprocess
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path

from scripts.utils.json_files import write_json
from specialist.loader.audio_markers import video_markers
from specialist.loader.audio_sync import resolve_ffmpeg
from specialist.loader.capture import probe_capture


def archive(folder, source):
  """Copy once, checking content on name collisions and incomplete transfers."""
  target = folder / source.name
  if target.exists() and source.samefile(target):
    return target
  with source.open("rb") as original:
    digest = hashlib.file_digest(original, "sha256").digest()
  if target.exists():
    with target.open("rb") as existing:
      if hashlib.file_digest(existing, "sha256").digest() != digest:
        raise ValueError(f"原片重名但内容不同：{target.name}")
  else:
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as temp:
      partial = Path(temp.name)
    try:
      shutil.copyfile(source, partial)
      with partial.open("rb") as copy:
        if hashlib.file_digest(copy, "sha256").digest() != digest:
          raise ValueError(f"复制校验失败：{source}")
      partial.replace(target)
    finally:
      partial.unlink(missing_ok=True)
  return target


def assignments(expected, detected, tolerance):
  """Match in a common clock. Tied alignments yield only their shared assignments."""
  if not expected or not detected:
    return [None] * len(expected)
  clocks = [d["time"] for d in detected]

  def match(offset):
    result = []
    for kind, stamp in expected:
      at = stamp + offset
      lo = bisect.bisect_left(clocks, at - tolerance)
      hi = bisect.bisect_right(clocks, at + tolerance)
      candidates = [j for j in range(lo, hi) if detected[j]["type"] == kind]
      result.append(candidates[0] if len(candidates) == 1 else None)
    used = Counter(result)
    return tuple(j if j is not None and used[j] == 1 else None for j in result)

  if len(expected) == len(detected) and all(
    k == d["type"] for (k, _), d in zip(expected, detected, strict=True)
  ):
    offsets = [
      d["time"] - stamp for (_, stamp), d in zip(expected, detected, strict=True)
    ]
    direct = match(statistics.median(offsets))
    if direct == tuple(range(len(expected))):
      return list(direct)
  # Candidate clock origins vote in sub-tolerance bins. Equal support (e.g.
  # repeated tasks with a missing pair) must never shift later task numbers.
  step = tolerance / 2
  bins = Counter(
    round((d["time"] - t) / step)
    for k, t in expected
    for d in detected
    if k == d["type"]
  )
  best, shared = 0, [None] * len(expected)
  for b in bins:
    if sum(bins.get(b + i, 0) for i in range(-3, 4)) < best:
      continue
    found = match(b * step)
    score = sum(j is not None for j in found)
    if score > best:
      best, shared = score, list(found)
    elif score == best:
      shared = [j if j == old else None for j, old in zip(found, shared, strict=True)]
  return shared


def windows(rows, markers, tolerance):
  # The PC logs playback requests. Both boundaries are at WAV completion.
  origin = rows[0]["start_ns"]
  expected = [
    (kind, (r[field] - origin) / 1e9 + 0.95)
    for r in rows
    for kind, field in (("start", "start_ns"), ("end", "end_ns"))
  ]
  ids = assignments(expected, markers, tolerance)
  records = []
  for i, row in enumerate(rows):
    a, b = ids[2 * i : 2 * i + 2]
    data = {"trial": f"{row['trial']:03d}", "status": "review"}
    if (
      a is not None
      and b == a + 1
      and markers[a]["source"] == markers[b]["source"]
      and markers[a]["time"] < markers[b]["time"]
    ):
      data.update(
        status="ready",
        source=markers[a]["source"],
        task_window_s=[markers[a]["local"], markers[b]["local"]],
      )
    else:
      data["reason"] = "声音缺失、重复、时序歧义或跨卷；请核对 markers.json"
    if row["excluded"]:
      data["status"] = "excluded"
    records.append(data)
  return records


def copy_window(source, dest, start, end):
  """Seek to a decode keyframe and copy packets. Return its original video time."""
  import av

  with av.open(str(source)) as media, av.open(str(dest), "w") as output:
    stream = media.streams.video[0]
    origin = stream.start_time or 0
    tick = stream.time_base
    media.seek(origin + int(start / tick), stream=stream, backward=True)
    saved = output.add_stream_from_template(stream)
    first = None
    for packet in media.demux(stream):
      if packet.pts is None or packet.dts is None:
        continue
      if packet.pts != packet.dts:
        raise ValueError("带 B 帧的录像无法保证曝光顺序，请检查 X3 原片录制格式")
      if (packet.pts - origin) * tick > end:
        break
      if first is None:
        if not packet.is_keyframe or (packet.pts - origin) * tick > start + 0.001:
          raise ValueError("重建窗口之前缺少可解码的关键帧")
        first = packet.pts
      packet.pts -= first
      packet.dts -= first
      packet.stream = saved
      output.mux(packet)
    if first is None:
      raise ValueError("重建窗口内没有视频包")
    return float((first - origin) * tick)


def build_trials(front, capture, records, out, session_id, context, notify):
  from specialist_dataset import schema

  from specialist.loader.parse_insv import load_insv
  from specialist.record import base
  from specialist.record.video import normalize_h264, video_chunks

  insv = load_insv(front)
  with tempfile.TemporaryDirectory(dir=out, prefix="remux-") as tmp:
    videos = {
      lens: normalize_h264(src, Path(tmp) / f"{lens}.mp4")
      for lens, src in (("front", front), ("rear", capture.rear_path))
    }
    for r in records:
      name = "trial_" + r["trial"]
      ident = f"{session_id}_{name}"
      start, end = r["task_window_s"]
      lo = max(0, start - context, float(insv.imu_timestamps[0]))
      hi = min(capture.duration, end + context, float(insv.imu_timestamps[-1]))
      if not lo <= start < end <= hi:
        r.update(status="review", reason="任务窗口超出视频或 IMU 覆盖区间")
        continue
      notify(f"正在裁剪 {name}（任务 {start:.2f}–{end:.2f} 秒）")
      root = out / name
      dest = schema.layer_rrd(root, schema.BASE, ident)
      dest.parent.mkdir(parents=True)
      streams = []
      for lens, mp4 in videos.items():
        clip = Path(tmp) / f"{lens}_window.mp4"
        shift = copy_window(mp4, clip, lo, hi)
        streams.append(
          video_chunks(clip, schema.video("cam00", lens), shift, (shift, hi))
        )
      sidecars = base.imu_chunks("cam00", insv, 0, (lo, hi))
      sidecars += base.exposure_chunks("cam00", insv, 0, (lo, hi))
      sidecars += base.calibration_chunks("cam00", insv)
      sidecars.append(base.capture_chunk("cam00", insv, front.name, 0, float("inf")))
      base.write_base_recording(dest, ident, streams, sidecars)
      # A small playable rear-lens clip of exactly the task interval. The base
      # retains both full-resolution lenses and the reconstruction context.
      subprocess.run(
        [
          resolve_ffmpeg(),
          "-nostdin",
          "-v",
          "error",
          "-ss",
          str(start),
          "-i",
          str(videos["rear"]),
          "-t",
          str(end - start),
          "-map",
          "0:v:0",
          "-an",
          "-vf",
          "scale=640:640",
          "-c:v",
          "libx264",
          "-pix_fmt",
          "yuv420p",
          "-threads",
          "2",
          "-movflags",
          "+faststart",
          str(root / "task.mp4"),
        ],
        check=True,
      )
      r.update(
        session_id=ident,
        reconstruction_window_s=[lo, hi],
        base=str(dest.relative_to(out)),
        preview=f"{name}/task.mp4",
        vicon_status="not_connected",
      )
      write_json(root / "trial.json", r)


def export(session, sources, context, tolerance, notify=print):
  rows = session.rows()
  if not rows or rows[-1]["end_ns"] is None:
    raise ValueError("请先录制并结束任务段")
  boots = session.db.execute(
    "SELECT DISTINCT boot_id FROM events WHERE kind IN ('start','end','discard_end')"
  ).fetchall()
  if len(boots) != 1:
    raise ValueError("任务跨越主机重启，单调时间轴中断，需要人工复核")
  if not sources or not math.isfinite(context) or context < 0 or not 0 < tolerance <= 5:
    raise ValueError("请提供原片，前后留白须非负，匹配容差须在 (0,5] 秒")
  raw = session.folder / "originals"
  raw.mkdir(exist_ok=True)
  volumes = []
  for source in sorted(set(sources)):
    m = re.fullmatch(r".*_(\d{8}_\d{6})_00_\d+\.insv", source.name)
    if not m:
      raise ValueError(f"请选择原名 _00_ 主镜头：{source.name}")
    rear = source.with_name(source.name.replace("_00_", "_10_", 1))
    if not rear.is_file():
      raise ValueError(f"缺少同目录后镜头：{rear.name}")
    notify(f"归档、校验双镜头：{source.name}")
    front = archive(raw, source)
    archive(raw, rear)
    volumes.append(
      (datetime.strptime(m[1], "%Y%m%d_%H%M%S"), front, probe_capture(front))
    )
  volumes.sort()
  markers = []
  for stamp, front, _ in volumes:
    notify(f"检测录音标记：{front.name}")
    shift = (stamp - volumes[0][0]).total_seconds()
    for m in video_markers(front):
      markers.append(
        dict(
          source=front.name, type=m["type"], local=m["time_s"], time=m["time_s"] + shift
        )
      )
  markers.sort(key=lambda m: m["time"])
  records = windows(rows, markers, tolerance)
  failed = {
    r[0]
    for r in session.db.execute(
      "SELECT DISTINCT trial FROM events WHERE kind='audio_error'"
    )
  }
  for record in records:
    if int(record["trial"]) in failed and record["status"] != "excluded":
      record.update(status="review", reason="现场播放标记音失败")
  exports = session.folder / "exports"
  exports.mkdir(exist_ok=True)
  with tempfile.TemporaryDirectory(dir=exports) as temp:
    out = Path(temp) / "batch"
    out.mkdir()
    write_json(out / "markers.json", markers)
    for _, front, capture in volumes:
      picked = [
        r for r in records if r["status"] == "ready" and r["source"] == front.name
      ]
      if picked:
        build_trials(front, capture, picked, out, session.id, context, notify)
    write_json(out / "trials.json", records)
    revision = session.db.execute("SELECT MAX(seq) FROM events").fetchone()[0]
    write_json(
      out / "session.json",
      dict(
        session_id=session.id,
        event_revision=revision,
        sources=[p.name for _, p, _ in volumes],
        context_s=context,
        tolerance_s=tolerance,
      ),
    )
    dest = exports / ("run_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.rename(dest)
  latest = session.folder / ".current.next"
  latest.unlink(missing_ok=True)
  latest.symlink_to(dest.relative_to(session.folder), target_is_directory=True)
  os.replace(latest, session.folder / "current")
  return dest, Counter(r["status"] for r in records)

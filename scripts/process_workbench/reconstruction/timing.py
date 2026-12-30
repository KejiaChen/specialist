"""Derived SD57 tables for new joint tasks. Never edit the transfer ledger or media."""

import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from ..core import devices as capture
from ..ingestion import online_archive as archive
from ..ingestion.verification import VerifiedFiles
from ..vision.image_config import SD57_MODE

BASE = "single/workbench/start_audio_v1"
TABLES = (
  "window.json",
  "center_matches.csv",
  "encoder_matches.csv",
  "x3/time_anchor.json",
  "x3/exposures.csv",
  "x3/frames.csv",
  "x3/imu_aligned.csv",
  "x3/sd_imu.json",
  "x3/video_imu.csv",
)


def timing_folder(ds, row):
  return (
    ds / (BASE if row.get("timing_hash") else archive.RAW) / row["batch"] / row["clip"]
  )


def hashes(folder):
  return {
    key: hashlib.sha256(archive.plain(folder / key).read_bytes()).hexdigest()
    for key in TABLES
  }


def align_one(raw, row, events, clock, queries, output):
  from scripts.pi_sd57 import sd57_align, sd57_sync

  from .sd57_clock import rows

  num = int(row["clip"])
  source = raw / row["clip"]
  start, stop = events[2 * num - 2 : 2 * num]
  video = archive.read(source / "x3/capture.json")
  archive.require(
    [(e["action"], e["clip"], e["key_ns"]) for e in (start, stop)]
    == [("START", num, row["start_ns"]), ("STOP", num, row["stop_ns"])]
    and video["start_ns"] == row["start_ns"]
    and video["stop_ns"] == row["stop_ns"],
    "踏板与视频段号或时间窗不一致",
  )
  lens = archive.read(source / "x3/lenses.json")[0]["path"]
  archive.require(
    archive.plain(source / "x3" / lens).parent == source / "x3", "镜头路径无效"
  )
  exposure = next(rows(source / "x3/frames.csv", "sd_us duration_s"), None)
  archive.require(exposure, "缺少首帧曝光记录")
  first = int(exposure["sd_us"]), float(exposure["duration_s"])
  cue = sd57_sync.start_pair(source / "x3" / lens, start)
  anchor = clock.anchor(cue, first, row["start_ns"], row["stop_ns"])
  (output / "x3").mkdir(parents=True)
  window = sd57_align.audit(raw, num, clock, queries, anchor, output=output)
  return dict(frames=window["matches"]["matched"], files=hashes(output))


def compute(raw, rows, key, dest, progress):
  from scripts.pi_sd57.sd57_align import CLIP_ERRORS
  from scripts.utils.json_files import write_json

  from .sd57_clock import MediaClock, low_rtt

  archive.require(shutil.which("ffmpeg"), "找不到 ffmpeg，无法读取开始音")
  session = archive.read(raw / "session.json")
  archive.require(
    session.get("mode") == SD57_MODE and session["clock"] == "CLOCK_MONOTONIC",
    "连续媒体时钟需要 X3 卡录 5.7K 联合采集包",
  )
  queries = list(low_rtt(archive.plain(raw / "media_time.csv")))
  clock = MediaClock(queries)
  dest.parent.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
    stage = Path(tmp) / raw.name
    stage.mkdir()
    results = {}
    for i, row in enumerate(rows):
      clip = row["clip"]
      progress("开始音与连续媒体时钟对齐", f"{raw.name} / {clip}", i, len(rows))
      out = stage / clip
      try:
        results[clip] = align_one(raw, row, session["events"], clock, queries, out)
      except CLIP_ERRORS as exc:
        if out.exists():
          shutil.rmtree(out)
        results[clip] = {"error": str(exc) or type(exc).__name__}
    write_json(stage / "timing.json", dict(source=key, clips=results))
    stage.rename(dest)
    progress("开始音与连续媒体时钟对齐", raw.name, len(rows), len(rows))


def verify_tables(dest, result, reuse_progress):
  common, _ = archive.validators()
  expected = {}
  for clip, info in result["clips"].items():
    if "error" not in info:
      archive.require(set(info["files"]) == set(TABLES), "本地对齐文件清单不一致")
      expected.update({f"{clip}/{k}": v for k, v in info["files"].items()})

  def snapshot():
    entries = {}
    for k in expected:
      st = archive.plain(dest / k).stat()
      entries[k] = [st.st_size, st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_dev]
    return entries

  cache = VerifiedFiles(dest, result, common)
  before = snapshot()
  if not (reuse_progress and cache.reuse(before, expected, reuse_progress)):
    for i, (k, checksum) in enumerate(expected.items()):
      if reuse_progress and i % 50 == 0:
        reuse_progress("校验对齐表", dest.name, i, len(expected))
      archive.require(common.sha(dest / k) == checksum, f"本地对齐结果已改变 {k}")
    if reuse_progress:
      reuse_progress("校验对齐表", dest.name, len(expected), len(expected))
  archive.require(snapshot() == before, "校验时本地对齐结果已改变")
  cache.save(before)


def processing_index(ds, cfg, index, *, create=None, verify=False, reuse_progress=None):
  """Apply timing to a copy. Raw frame counts remain bound to the transfer receipts."""
  if not capture.continuous(cfg) or cfg.get("local_realign"):
    return index
  rows = [r.copy() for r in index["rows"]]
  for name, key in index["batches"].items():
    if key.get("kind") == "local_realign_v1":
      continue  # The original linked clips already carry the verified timing tables.
    batch = [r for r in rows if r["batch"] == name]
    dest = archive.safe_dir(ds / BASE / name)
    if create and not dest.exists():
      compute(ds / archive.RAW / name, batch, key, dest, create)
    result = archive.read(dest / "timing.json")
    archive.require(
      result["source"] == key and set(result["clips"]) == {r["clip"] for r in batch},
      "本地时间窗与回传批次不符",
    )
    if verify:
      verify_tables(dest, result, reuse_progress)
    for row in batch:
      info = result["clips"][row["clip"]]
      if "error" in info:
        row.update(excluded=True, issue="对齐未通过 · " + info["error"], frames=0)
        continue
      digest = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()
      row.update(frames=info["frames"], timing_hash=digest)
  return dict(index, rows=rows)

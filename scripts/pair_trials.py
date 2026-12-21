"""Run the single-camera batch in one process under pair_x3_vicon.sh's output lock."""

import contextlib
import csv
import fcntl
import os
import sys
import traceback
from collections import Counter
from pathlib import Path

from checked_single_base import checked_base
from convert_mocap import (
  SessionRecording,
  pair_linear_speed,
  read_keyframe_poses,
  session_clock,
)
from dataset_layout import DatasetLayout
from match_estimate import estimate_candidates, select_estimate
from publish_pairing import FIELDS, publish
from vicon_tracks import read_source


def one(paths, what):
  found = list(paths)
  if len(found) != 1:
    raise ValueError(f"应有唯一的{what}，找到 {len(found)} 个")
  return found[0]


def pair_one(layout, row, ids, size, overlap, log):
  n = row["trial"]
  raw = one(layout.raw.glob(f"trial_[0-9][0-9][0-9][0-9][0-9][0-9]_{n}"), "试次目录")
  front = one(raw.glob("*_00_*.insv"), "主镜头")
  rear = front.with_name(front.name.replace("_00_", "_10_", 1))
  source = one(
    layout.vicon.glob(f"*_{raw.name.removeprefix('trial_')}.csv"), "Vicon CSV"
  )
  for p in (front, rear, source):
    if not p.is_file() or not p.stat().st_size or not os.access(p, os.R_OK):
      raise ValueError(f"缺少可读输入：{p}")

  fd = os.open(raw, os.O_RDONLY)
  try:
    fcntl.flock(fd, fcntl.LOCK_EX)
    # Only reconstruction builds a missing base. Workbench retries those trials.
    roots = layout.reconstruction_folders(raw.name, ids, size)
    folder = next((p for p in roots if (p / "base").is_dir()), None)
    if folder is None:
      print("缺少 X3 base，请先重建")
      row["status"] = "needs_estimate"
      return
    base = checked_base(folder, front, rear, reuse_digests=True)
    print(f"匹配使用 base：{base}")
    row["session_id"] = base.stem
    estimate = select_estimate(
      estimate_candidates(layout, raw.name, base.stem, ids, size), base.stem, ids, size
    )
    if estimate is None:
      row["status"] = "needs_estimate"
      return
    poses = read_keyframe_poses(estimate)
    timing = None
    if row["pairing_window"] == "audio":
      with contextlib.closing(SessionRecording(base)) as session:
        timing = session.audio_marker_timing(front)
  finally:
    os.close(fd)

  bodies, digest = read_source(source)
  with log.open("w") as stream, contextlib.redirect_stdout(stream):
    print(f"线速度配对使用轨迹：{estimate}")
    origin, window = 0.0, None
    if timing is not None:
      origin, window = timing.start_onset_s, timing.pairing_window
      row["start_onset_s"] = f"{origin:.6f}"
      print(f"X3 start tone onset (session s): {origin:.6f}")
      print(f"X3 audio window (session s): {window[0]:.6f} .. {window[1]:.6f}")
    paired = pair_linear_speed(bodies, poses, overlap, window, offset_origin_s=origin)
    accepted = [k for k, (_, result) in paired.items() if result.ok]
    row["status"] = "review"
    if not paired:
      print("no rigid body could be matched to a capture")
      return
    name = (
      one(accepted, "成功匹配的刚体")
      if accepted
      else max(paired, key=lambda k: paired[k][1].corr)
    )
    slot, result = paired[name]
    row["overlap_fraction"] = result.overlap_fraction
    if result.overlap_fraction > 0:
      row.update(
        corr=f"{result.corr:.3f}",
        peak_ratio=result.peak_ratio,
        second_corr=result.second_corr,
      )
    if not accepted:
      return
    clock = session_clock(paired)
    row.update(
      status="pass",
      signal="speed",
      offset_s=f"{clock.offset:.5f}",
      corr=f"{clock.corr:.3f}",
      vicon_file=source.name,
      vicon_sha256=digest,
      body=name,
      slot=slot,
      body_offset_s=result.offset,
      body_corr=result.corr,
    )
    if timing is not None:
      row["audio_offset_s"] = f"{clock.vicon_time(origin):+.5f}"
      print(f"start tone offset (Vicon s): {row['audio_offset_s']}")
    print(f"session clock (speed): offset={clock.offset:.5f}s corr={clock.corr:.3f}")


def main(dataset, run, ids, size, overlap, window, *trials):
  layout = DatasetLayout(Path(dataset), "single")
  run = Path(run)
  counts = Counter()
  with (run / "summary.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    for n in trials:
      print(f"处理 {n}", flush=True)
      row = dict(trial=n, pairing_window=window, storage="offset")
      log = run / "logs" / f"{n}_sync.log"
      with (run / "logs" / f"{n}_process.log").open("w") as proc:
        try:
          with contextlib.redirect_stdout(proc), contextlib.redirect_stderr(proc):
            pair_one(layout, row, ids, size, float(overlap), log)
        except (Exception, SystemExit) as exc:
          traceback.print_exc(file=proc)
          if log.exists():
            with log.open("a") as sync:
              traceback.print_exc(file=sync)
          print(f"{n} 配对失败：{exc}", file=sys.stderr)
          row = dict(trial=n, pairing_window=window, storage="offset", status="error")
      writer.writerow(row)
      f.flush()
      counts[row["status"]] += 1
      print(n, row["status"], row.get("audio_offset_s", row.get("offset_s", "")))
  publish(run.parent, run)
  print(
    f"共 {len(trials)} 条，通过 {counts['pass']}，缺轨迹 {counts['needs_estimate']}，"
    f"待复核 {counts['review']}，执行出错 {counts['error']}"
  )
  print(run.parent / "summary.csv")
  return int(bool(counts["error"]))


if __name__ == "__main__":
  sys.exit(main(*sys.argv[1:]))

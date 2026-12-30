"""Replay a Specialist mother or TCP-relative training dataset in Rerun."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import rerun as rr
import rerun.blueprint as bp
from scipy.spatial.transform import Rotation

if not __package__:
  sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.process_workbench.core.paths import ROOT
from scripts.process_workbench.training.export import paths


def layout(title):
  return bp.Blueprint(
    bp.Vertical(
      bp.Horizontal(
        bp.Spatial2DView(origin="/rgb", name="Wrist RGB"),
        bp.Spatial3DView(origin="/tcp", name=title),
      ),
      bp.Horizontal(
        bp.TextDocumentView(origin="/sample", name="Sample"),
        bp.TimeSeriesView(
          origin="/opening",
          name="Gripper opening",
          axis_y=bp.ScalarAxis(range=[0, 1]),
          time_ranges=[
            bp.VisibleTimeRange(
              "playback",
              start=bp.TimeRangeBoundary.cursor_relative(seconds=-5),
              end=bp.TimeRangeBoundary.cursor_relative(seconds=5),
            )
          ],
        ),
        column_shares=[1, 2],
      ),
      row_shares=[3, 1],
    ),
    bp.TimePanel(timeline="playback", state="Expanded", play_state="Playing"),
    bp.BlueprintPanel(expanded=False),
    bp.SelectionPanel(expanded=False),
  )


def select_episodes(episodes, trial, segment):
  if trial is None:
    # The export groups training and validation episodes separately.
    selected = sorted(episodes, key=lambda e: (int(e["trial"]), e["segment_index"]))
  else:
    selected = [
      e for e in episodes if e["trial"] == trial and e["segment_index"] == segment
    ]
  if not selected:
    raise ValueError("没有可回放的试次，请检查试次编号、分段和排除记录")
  return selected


def log_episode(root, info, ep, offset, absolute):
  data, video = paths(root, info, ep["episode_index"])
  table = pq.read_table(data)
  n = len(table)
  if (
    not n
    or n != ep["length"]
    or any(
      not np.all(table[key].to_numpy() == ep[key])
      for key in ("trial", "segment_index", "episode_index")
    )
  ):
    raise ValueError("试次清单与 Parquet 内容不一致")
  rows = table[
    "video_frame_index" if "video_frame_index" in table.column_names else "frame_index"
  ].to_numpy()
  if not np.array_equal(rows, np.arange(n) * info.get("video_stride", 1)):
    raise ValueError("视频帧映射错误")
  # Keep each MP4 compressed. Only the frame references use the global clock.
  asset = rr.AssetVideo(path=video)
  stamps = asset.read_frame_timestamps_nanos()
  if rows[-1] >= len(stamps) or len(stamps) != ep.get("video_frames", n):
    raise ValueError(f"视频帧数与清单不一致：{video}")
  ref = f"/videos/episode_{ep['episode_index']}"
  rr.log(ref, asset, static=True)
  times = (offset + np.arange(n)) / info["fps"]
  index = [rr.TimeColumn("playback", duration=times)]
  rr.send_columns(
    "rgb",
    index,
    rr.VideoFrameReference.columns(timestamp=stamps[rows], video_reference=[ref] * n),
  )
  if absolute:
    points = np.array(table["tcp_position_m"].to_pylist())
    rot = Rotation.from_quat(table["tcp_quaternion_xyzw"].to_pylist()).as_matrix()
    signals = {"current": table["gripper_opening_normalized"].to_numpy()}
    # Replace the full trajectory at the first displayed frame of each segment.
    rr.send_columns(
      "tcp/path",
      [rr.TimeColumn("playback", duration=times[:1])],
      rr.LineStrips3D.columns(strips=[points], colors=[[67, 192, 218]]),
    )
  else:
    chunk = (
      table["action.chunk"]
      .combine_chunks()
      .values.values.to_numpy()
      .reshape(n, info["prediction_steps"], 10)
    )
    lines = np.zeros((n, chunk.shape[1] + 1, 3), dtype=np.float32)
    lines[:, 1:] = chunk[:, :, :3]
    rr.send_columns(
      "tcp/path",
      index,
      rr.LineStrips3D.columns(strips=lines, colors=[[255, 175, 69]] * n),
    )
    points = lines[:, -1]
    # Relative targets store the first two rotation matrix rows.
    a, b = chunk[:, -1, 3:6], chunk[:, -1, 6:9]
    rot = np.stack((a, b, np.cross(a, b)), axis=1)
    signals = {"next": chunk[:, 0, -1], "horizon": chunk[:, -1, -1]}
  for name, values in signals.items():
    if offset:
      # Break the plotted line between independent trials.
      rr.set_time("playback", duration=(offset - 0.5) / info["fps"])
      rr.log(f"opening/{name}", rr.Clear.flat())
    rr.send_columns(f"opening/{name}", index, rr.Scalars.columns(scalars=values))
  arrows = rr.Arrows3D.columns(
    origins=np.repeat(points, 3, axis=0),
    vectors=(rot.transpose(0, 2, 1) * 0.04).reshape(-1, 3),
    colors=[[230, 67, 67], [68, 202, 110], [73, 130, 255]] * n,
  ).partition([3] * n)
  rr.send_columns("tcp/pose", index, arrows)
  caption = f"Trial {ep['trial']}   |   Segment {ep['segment_index']}   |   {ep['split']}   |   {info['fps']} Hz"
  text = [
    f"{caption}\nRow {i + 1}/{n}   |   MP4 frame {rows[i]}\nCapture {t:.3f} s"
    for i, t in enumerate(table["capture_time_s"].to_numpy())
  ]
  rr.send_columns("sample", index, rr.TextDocument.columns(text=text))
  return n


def replay(root, trial, segment, save):
  config = root / ("config" if (root / "config/info.json").is_file() else "meta")
  info = json.loads((config / "info.json").read_text())
  episodes = select_episodes(
    [json.loads(s) for s in (config / "episodes.jsonl").read_text().splitlines()],
    trial,
    segment,
  )
  absolute = "tcp_position_m" in info["features"]
  if absolute:
    title = "TCP in reconstruction world (m)"
  elif info.get("action_representation") == "ee_relative":
    title = f"Next {info['prediction_steps']} targets in current TCP frame (m)"
  else:
    raise ValueError("支持逐帧 TCP 或 ee_relative 训练窗口")
  scope = f"{trial}-{segment}" if trial is not None else "all"
  rr.init(f"Specialist-{root.name}-{scope}", strict=True)
  if save:
    if save.exists():
      raise FileExistsError(save)
    rr.save(save, default_blueprint=layout(title))
  else:
    ffmpeg = ROOT / "tools/ffmpeg/bin"
    os.environ["PATH"] = f"{ffmpeg}{os.pathsep}{os.environ.get('PATH', '')}"
    rr.spawn(
      executable_path=str(Path(sys.executable).with_name("rerun")),
      default_blueprint=layout(title),
    )
  offset = 0
  try:
    for i, ep in enumerate(episodes, 1):
      if i == 1 or i % 25 == 0 or i == len(episodes):
        print(
          f"{i}/{len(episodes)}   Trial {ep['trial']}   {offset / info['fps']:.2f} s",
          flush=True,
        )
      offset += log_episode(root, info, ep, offset, absolute)
  finally:
    rr.disconnect()
  print(
    f"{root.name}   {len({ep['trial'] for ep in episodes})} trials   {offset} frames   {offset / info['fps']:.2f} s"
  )


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("dataset", type=Path)
  scope = parser.add_mutually_exclusive_group(required=True)
  scope.add_argument("--trial", type=lambda value: value.zfill(3))
  scope.add_argument(
    "--all", action="store_true", help="Play all trials and segments in numeric order"
  )
  parser.add_argument("--segment", type=int)
  parser.add_argument("--save", type=Path, help="Write an RRD instead of opening Rerun")
  args = parser.parse_args()
  if args.all and args.segment is not None:
    parser.error("--segment 仅用于单条试次回放")
  try:
    replay(args.dataset, args.trial, args.segment or 0, args.save)
  except (ValueError, OSError) as exc:
    parser.error(str(exc))

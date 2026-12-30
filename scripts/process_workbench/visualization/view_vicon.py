"""Open one scored trial with synchronized X3 video and Vicon comparison plots."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as bp
from specialist_dataset import schema
from specialist_dataset.read import read_keyframe_poses

if not __package__:
  sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts import score_mocap as score
from scripts.match_estimate import recording
from scripts.process_workbench.core.paths import ROOT
from scripts.process_workbench.vicon.report import scored_rows
from scripts.reconstruction_reports import read_table

SLOT = "cam00"
BODY = "specialist1"


@dataclass
class Comparison:
  times: np.ndarray
  specialist: np.ndarray
  vicon: np.ndarray
  breaks: np.ndarray

  @property
  def delta(self):
    return self.specialist - self.vicon

  @property
  def error(self):
    return np.linalg.norm(self.delta, axis=1)


def reconstruction(folder, trial):
  """Offline runs have a local ledger. Online runs pin a specific build."""
  row = scored_rows(folder)[trial]
  if (folder / "reconstruction.csv").is_file():
    return row
  pair = read_table(folder / "pairing.csv")[1][trial]
  if (
    pair["status"] != "pass"
    or pair["session_id"] != Path(row["estimate"]).stem
    or pair["online_key"] != row["online_key"]
  ):
    raise ValueError("在线配对与评分所用的重建版本不一致")
  return row


def diagnostic(folder, result, row, poses, *, metrics=False):
  trial = result["trial"]
  mocap = folder / "paired_mocap" / f"{trial}.rrd"
  recording(mocap, Path(row["estimate"]).stem)
  body = score.read_mocap_layer(mocap)[BODY]
  times = poses.kf_times_by_slot[SLOT]
  markers, covered = score._resample(body.times, body.positions, times)
  start, end = float(row["state_start_s"]), float(row["state_end_s"])
  idx = np.flatnonzero(covered & (times >= start) & (times <= end))
  if len(idx) != int(result["full_frames"]) or not len(idx):
    raise ValueError("有效帧数与原评分不符，请检查配对数据和状态时间窗")
  lever = None
  if result["stage"] != "candidate":
    calibration = json.loads((folder / "calibration.json").read_text())
    if (
      calibration["trial"] != result["calibration_trial"]
      or calibration["device_frame"] != f"{SLOT}/body"
      or calibration["to_body"] != BODY
    ):
      raise ValueError("本次评分的杆臂标定与试次不匹配")
    lever = np.asarray(calibration["lever_m"], dtype=float)
    if lever.shape != (3,) or not np.isfinite(lever).all():
      raise ValueError("杆臂标定无效")
  xyz = poses.kf_translations_by_slot[SLOT][idx]
  rotations = poses.kf_rotations_by_slot[SLOT][idx]
  _, fit, lever = score.fit_camera_trajectory(xyz, rotations, markers[idx], lever)
  # The recorded scale is a rejection diagnostic, never a trajectory correction.
  reference = score.camera_reference(fit, markers[idx], rotations, lever)
  if metrics:
    return score._align(xyz + rotations @ lever, markers[idx]).scale, fit.ate_mm
  return times[idx], reference, fit.ate_mm


def compare(poses, times, reference, errors):
  """Match exact scored keyframes, with explicit line breaks across missing samples."""
  clock = poses.kf_times_by_slot[SLOT]
  if (
    times.ndim != 1
    or not len(times)
    or not np.isfinite(times).all()
    or not np.all(np.diff(times) > 0)
    or not np.all(np.diff(clock) > 0)
  ):
    raise ValueError("轨迹时间戳为空或未严格递增")
  idx = np.searchsorted(clock, times)
  if idx[-1] >= len(clock) or not np.array_equal(clock[idx], times):
    raise ValueError("评分时间戳与重建关键帧不匹配")
  if reference.shape != (len(times), 3) or errors.shape != times.shape:
    raise ValueError("评分轨迹与误差长度不一致")
  breaks = np.flatnonzero(np.diff(idx) > 1)
  data = Comparison(
    times, poses.kf_translations_by_slot[SLOT][idx] * 1000, reference * 1000, breaks
  )
  if not np.isfinite(data.error).all() or not np.allclose(
    data.error, errors, rtol=0, atol=0.001
  ):
    raise ValueError("轨迹距离与评分误差不一致，请检查重建版本")
  return data


def trial_metrics(folder, result, row=None):
  """Reconstruct the original scale, never use the rounded rejection log."""
  trial = result["trial"]
  if row is None:
    row = reconstruction(folder, trial)
  estimate = Path(row["estimate"])
  recording(estimate, estimate.stem)
  poses = read_keyframe_poses(estimate)
  if result["status"] == "scale_rejected":
    scale, errors = diagnostic(folder, result, row, poses, metrics=True)
  else:
    with np.load(folder / "scores" / f"{trial}_{result['stage']}.npz") as saved:
      times = saved["times"]
      errors = saved["ate_mm"]
      data = compare(poses, times, saved["poses"][:, :3, 3], errors)
      idx = np.searchsorted(poses.kf_times_by_slot[SLOT], times)
      # Undo the camera-origin correction on both sides. The saved rigid
      # transform preserves scale, so no second Vicon timestamp fit is needed.
      arm = poses.kf_rotations_by_slot[SLOT][idx] @ saved["lever_m"]
      scale = score._align(data.specialist / 1000 + arm, data.vicon / 1000 + arm).scale
  return dict(
    trial=trial,
    status=result["status"],
    stage=result["stage"],
    scale=float(scale),
    frames=len(errors),
    rmse_mm=float(np.sqrt(np.mean(errors**2))),
    **{f"p{q}_mm": float(np.percentile(errors, q)) for q in (50, 90, 99)},
  )


def load_comparison(folder, trial):
  result = read_table(folder / "summary.csv")[1][trial]
  status, stage = result["status"], result["stage"]
  if status not in ("pass", "scale_rejected") or stage not in (
    "candidate",
    "holdout",
    "recheck",
  ):
    raise ValueError("本试次没有可用的 Vicon 对比结果，请检查时间配对与评分状态")
  row = reconstruction(folder, trial)
  estimate = Path(row["estimate"])
  recording(estimate, estimate.stem)
  poses = read_keyframe_poses(estimate)
  if status == "pass":
    with np.load(folder / "scores" / f"{trial}_{stage}.npz") as saved:
      data = compare(poses, saved["times"], saved["poses"][:, :3, 3], saved["ate_mm"])
  else:
    data = compare(poses, *diagnostic(folder, result, row, poses))
  if len(data.times) != int(result["full_frames"]):
    raise ValueError("评分帧数不一致")
  base = schema.layer_rrd(estimate.parents[1], schema.BASE, estimate.stem)
  return result, base, data


def layout(result, video):
  trial = result["trial"]
  rejected = result["status"] == "scale_rejected"
  label = f"Trial {trial}  |  "
  if rejected:
    label += f"严格评估尺度超限  ·  拟合尺度 {result['rejected_scale']}"
  else:
    label += "标定" if result["stage"] == "candidate" else "独立验证"
  plots = [
    bp.TimeSeriesView(
      origin=f"/comparison/{key}",
      name=f"{name}  (mm)",
      axis_x=bp.TimeAxis(link="LinkToGlobal"),
      interaction=bp.PlotInteraction(tooltip_mode="All"),
    )
    for key, name in [
      ("X", "X"),
      ("Y", "Y"),
      ("Z", "Z"),
      ("error", "三维总误差"),
      ("delta", "各轴误差 · Specialist − Vicon"),
    ]
  ]
  left = bp.TextDocumentView(origin="/info", name=label)
  if video:
    left = bp.Vertical(
      bp.Spatial2DView(
        origin="/" + schema.lens(SLOT, "rear"), name=f"X3 后镜头  |  Trial {trial}"
      ),
      left,
      row_shares=[3, 1],
    )
  return bp.Blueprint(
    bp.Horizontal(left, bp.Vertical(*plots), column_shares=[2, 3]),
    bp.TimePanel(
      timeline=schema.TIMELINE,
      state="Collapsed",
      play_state="Paused",
    ),
    bp.BlueprintPanel(expanded=False),
    bp.SelectionPanel(expanded=False),
  )


def write_layer(path, session, result, data, video):
  rec = rr.RecordingStream(
    schema.APPLICATION_ID, recording_id=session, send_properties=not video
  )
  rec.save(path)
  try:
    info = []
    if result["status"] == "scale_rejected":
      info.append("**严格评估尺度超限 · 保留原始尺度差异**")
    if not video:
      info.append("**缺少 X3 后镜头视频，无法联动 · Video unavailable**")
    peak = int(np.argmax(data.error))
    info.extend(
      [
        f"Trial {result['trial']} · {len(data.times)} frames · {data.times[0]:.3f} – {data.times[-1]:.3f} s",
        f"最大偏差 **{data.error[peak]:.2f} mm** · {data.times[peak]:.3f} s",
        "Δ = Specialist − Vicon (mm)",
        "右键曲线定位视频 · Right-click a plot to seek"
        if video
        else "仅显示有效配对区间",
      ]
    )
    rec.log(
      "info",
      rr.TextDocument("\n\n".join(info), media_type="text/markdown"),
      static=True,
    )
    index = [
      rr.TimeColumn(
        schema.TIMELINE, duration=np.rint(data.times * 1e9).astype("timedelta64[ns]")
      )
    ]
    for i in data.breaks:
      rec.set_time(
        schema.TIMELINE, duration=float((data.times[i] + data.times[i + 1]) / 2)
      )
      rec.log("comparison", rr.Clear.recursive())

    def line(group, name, values, color):
      entity = f"comparison/{group}/{name}"
      rec.log(entity, rr.SeriesLines(names=name, colors=color, widths=2), static=True)
      rec.send_columns(entity, index, rr.Scalars.columns(scalars=values))

    blue, orange, green = (63, 169, 255), (255, 162, 64), (50, 201, 144)
    for i, axis in enumerate("XYZ"):
      line(axis, "Specialist", data.specialist[:, i], blue)
      line(axis, "Vicon", data.vicon[:, i], orange)
      line("delta", "Δ" + axis, data.delta[:, i], (blue, orange, green)[i])
    line("error", "3D", data.error, (235, 106, 130))
  finally:
    rec.disconnect()


@contextmanager
def comparison_url(folder, trial, temporary):
  """Bind the layout to this trial before starting the viewer, not in a file-load race."""
  result, base, data = load_comparison(folder, trial)
  video = False
  if base.is_file():
    reader = recording(base, base.stem)
    video = "/" + schema.video(SLOT, "rear") in {
      str(p) for p in reader.store().schema().entity_paths()
    }
  blueprint = temporary / "comparison.rbl"
  layer = temporary / "comparison.rrd"
  write_layer(layer, base.stem, result, data, video)
  # The catalog gives the two layers one segment and its own blueprint identity.
  # Serve only on loopback, and keep the temporary files until the viewer exits.
  with rr.server.Server(
    host="127.0.0.1", datasets={"comparison": [str(base if video else layer)]}
  ) as server:
    entry = rr.catalog.CatalogClient(server.url()).get_dataset("comparison")
    if video:
      entry.register([layer.as_uri()], layer_name="curves").wait()
    layout(result, video).save(str(entry.id), blueprint)
    entry.register_blueprint(blueprint.as_uri(), set_default=True)
    peak = timedelta(seconds=float(data.times[np.argmax(data.error)]))
    # Rerun formats fractional seconds with thin spaces for display.
    yield entry.segment_url(base.stem, schema.TIMELINE, peak).replace("\u2009", "")


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("score_dir", type=Path)
  parser.add_argument("trial")
  args = parser.parse_args()
  rr.set_strict_mode(True)
  os.environ["PATH"] = (
    f"{ROOT / 'tools/ffmpeg/bin'}{os.pathsep}{os.environ.get('PATH', '')}"
  )
  with (
    tempfile.TemporaryDirectory(prefix="specialist-vicon-") as tmp,
    comparison_url(args.score_dir, args.trial, Path(tmp)) as url,
  ):
    viewer = Path(sys.executable).with_name("rerun")
    return subprocess.run(
      [
        viewer,
        url,
        "--bind",
        "127.0.0.1",
        "--port",
        "auto",
        "--video-decoder",
        "prefer_software",
      ]
    ).returncode


if __name__ == "__main__":
  try:
    sys.exit(main())
  except (ValueError, OSError, KeyError, RuntimeError) as exc:
    sys.exit(f"无法打开轨迹对比：{exc}")

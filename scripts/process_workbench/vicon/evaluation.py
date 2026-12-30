"""Compare archived online X3 keyframes with synced Vicon Tracker recordings."""

import contextlib
import csv
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.process_workbench.core.jobs import (
  online_vicon_root,
  ordered_anchor_ids,
)

# The offline evaluator and Tracker reader also use standalone script imports.
from scripts.process_workbench.core.paths import SCRIPTS
from scripts.process_workbench.ingestion import online_archive as archive
from scripts.process_workbench.reconstruction.pipeline import (
  source_profile,
  version_key,
)
from scripts.process_workbench.vision.image_config import SD57_MODE
from scripts.reconstruction_reports import read_table
from scripts.utils.archive_exclusions import MANIFEST, excluded_names

BODY = "specialist1"
SLOT = "cam00"


def clock_offset(row, session, manifest, sync):
  """CSV time at X3 video_time zero, before correcting for Tracker latency."""
  if not (
    sync["session"] == row["batch"] == manifest["batch"]
    and sync["clip"] == int(row["clip"])
    and row["clip"] == manifest["clip"]
    and row["trial"] == manifest["trial"]
    and session["boot_id"] == sync["boot_id"]
    and session["clock"] == sync["clock"] == "CLOCK_MONOTONIC"
    and sync["status"] == "complete"
    and not sync["pose_gap_over_100ms"]
    and sync["pi_start_ns"] == row["start_ns"] == manifest["start_ns"]
    and sync["pi_stop_ns"] == row["stop_ns"] == manifest["stop_ns"]
    and (
      (
        manifest.get("mode") == SD57_MODE
        and manifest["origin_pi_ns"]
        <= row["start_ns"]
        <= manifest["exposure_center_pi_ns"][0]
        < row["stop_ns"]
        and abs(
          manifest["origin_pi_ns"]
          + round(manifest["task_window_s"][0] * 1e9)
          - row["start_ns"]
        )
        <= 1
      )
      or (
        manifest.get("mode") != SD57_MODE
        and row["start_ns"] <= manifest["origin_pi_ns"] < row["stop_ns"]
      )
    )
    and sync["first_udp_pc_ns"] - sync["pc_start_ns"] == sync["first_udp_from_start_ns"]
    and sync["pc_start_ns"] - sync["pi_start_ns"] == sync["pc_minus_pi_ns"]
  ):
    raise ValueError("Vicon 同步记录与采集会话或有效窗口不符")
  return (
    manifest["origin_pi_ns"] - row["start_ns"] - sync["first_udp_from_start_ns"]
  ) * 1e-9


def pair(ds, row, build, folder, out):
  from convert_mocap import (
    base_tag_ids,
    pair_linear_speed,
    read_keyframe_poses,
    session_clock,
    write_layer,
  )
  from vicon_tracks import read_source

  n = row["trial"]
  source = folder / f"{row['batch']}_{row['clip']}.csv"
  if (folder / MANIFEST).exists() and source.name in excluded_names(
    (folder / MANIFEST).read_bytes()
  ):
    raise ValueError("录制端已排除")
  session = archive.read(ds / archive.RAW / row["batch"] / "session.json")
  estimate = Path(build["estimate"])
  manifest = archive.read(estimate.parents[1] / "online.json")
  if manifest["session_id"] != estimate.stem or build["state_boundary"] != "online":
    raise ValueError("在线重建会话不符")
  sidecar = source.with_suffix(".sync.json")
  sync = archive.read(sidecar)
  prior = clock_offset(row, session, manifest, sync)
  bodies, digest = read_source(archive.plain(source))
  body = bodies[BODY]
  if (
    len(body.times) != sync["pose_rows"]
    or sync["fps"] <= 0
    or abs(body.times[-1] - (sync["last_frame"] - sync["first_frame"]) / sync["fps"])
    > 0.0001
  ):
    raise ValueError("Vicon 帧数或时长与同步记录不符")
  window = (float(build["state_start_s"]), float(build["state_end_s"]))
  poses = read_keyframe_poses(estimate)
  matched = pair_linear_speed({BODY: body}, poses, 0.75, window, offset_origin_s=-prior)
  slot, match = matched[BODY]
  if slot != SLOT or not match.ok:
    raise ValueError("线速度配对未通过")
  clock = session_clock(matched)
  mocap = out / "paired_mocap" / f"{n}.rrd"
  write_layer(
    mocap,
    estimate.stem,
    {BODY: body},
    matched,
    clock,
    "speed",
    source.name,
    base_tag_ids(estimate),
  )
  data = dict(
    trial=n,
    status="pass",
    signal="speed",
    vicon_file=source.name,
    vicon_sha256=digest,
    sync_sha256=hashlib.sha256(sidecar.read_bytes()).hexdigest(),
    session_id=estimate.stem,
    online_key=build["online_key"],
    prior_s=prior,
    offset_s=f"{clock.offset:.9f}",
    correction_ms=round(1000 * (clock.offset - prior), 4),
    corr=f"{match.corr:.6f}",
    overlap_fraction=match.overlap_fraction,
    peak_ratio=match.peak_ratio,
    second_corr=match.second_corr,
  )
  return data, (estimate, mocap), window, (poses, body, prior, clock.offset)


def residuals(sample, window, lever):
  from scripts.score_mocap import _align, _resample

  poses, body, prior, offset = sample
  t = poses.kf_times_by_slot[SLOT]
  xyz = poses.kf_translations_by_slot[SLOT] + poses.kf_rotations_by_slot[SLOT] @ lever
  truth, valid = _resample(body.times, body.positions, t + offset)
  valid &= (t >= window[0]) & (t <= window[1])
  scale = _align(xyz[valid], truth[valid]).scale
  fit = _align(xyz[valid], truth[valid], with_scale=False)
  # Compare timing on exactly the same frames, with the same physical lever.
  initial, both = _resample(body.times, body.positions, t + prior)
  both &= valid
  before, after = [
    _align(xyz[both], v[both], with_scale=False).ate_mm for v in (initial, truth)
  ]
  return scale, t[valid], fit.ate_mm, before, after


def stats(values):
  return dict(
    frames=len(values),
    rmse_mm=float(np.sqrt(np.mean(values**2))),
    **{f"p{q}_mm": float(np.percentile(values, q)) for q in (50, 90, 99)},
  )


def table(path, items):
  fields = list(dict.fromkeys(k for item in items for k in item))
  with path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(items)


def diagnostics(out, results, samples, windows):
  lever = np.asarray(archive.read(out / "calibration.json")["lever_m"])
  rows = []
  all_errors, accepted, before, after = [], [], [], []
  for n, r in sorted(results.items()):
    if r["status"] not in ("pass", "scale_rejected"):
      continue
    scale, t, e, old, new = residuals(samples[n], windows[n], lever)
    if r["status"] == "pass":
      with np.load(out / "scores" / f"{n}_{r['stage']}.npz") as saved:
        np.testing.assert_allclose(t, saved["times"], atol=1e-8)
        np.testing.assert_allclose(e, saved["ate_mm"], atol=0.001)
    rows.append(
      dict(trial=n, stage=r["stage"], status=r["status"], scale=scale, **stats(e))
    )
    if r["stage"] == "holdout":
      all_errors.append(e)
      before.append(old)
      after.append(new)
      if r["status"] == "pass":
        accepted.append(e)
  table(out / "diagnostics.csv", rows)
  report = {}
  for name, group in (
    ("all_holdouts", all_errors),
    ("passed_holdouts", accepted),
    ("clock_only_common", before),
    ("speed_aligned_common", after),
  ):
    if group:
      report[name] = dict(trials=len(group), **stats(np.concatenate(group)))
  (out / "metrics.json").write_text(json.dumps(report, indent=2))
  return report


def compare(job, index):
  sys.path[:0] = [str(SCRIPTS), str(SCRIPTS.parents[1] / "vicon/processing")]
  from align_right_batch import evaluate_layers

  state = job.state
  if not state.get("build"):
    raise ValueError("请先完成在线重建")
  cfg = job.cfg
  build = Path(state["build"])
  _, built = read_table(build / "reconstruction.csv")
  args = SimpleNamespace(anchor_ids=ordered_anchor_ids(cfg), anchor_size=cfg["size"])
  raw = online_vicon_root(cfg)
  parent = archive.safe_dir(job.ds / "single/reconstruction")
  out = Path(tempfile.mkdtemp(prefix="run_vicon_", dir=parent))
  print("在线 Vicon 评分", out, flush=True)
  for sub in ("logs", "scores", "paired_mocap"):
    (out / sub).mkdir()
  pairs, layers, sync, windows, samples = {}, {}, {}, {}, {}
  records = []
  excluded = parent / "exclusions.csv"
  excluded = (
    {n for n, r in read_table(excluded)[1].items() if r["status"] == "excluded"}
    if excluded.exists()
    else set()
  )
  for i, row in enumerate(index["rows"]):
    n = row["trial"]
    job.progress("Vicon 同步核验与配对", n, i, len(index["rows"]))
    status = "excluded" if n in excluded or row["excluded"] else "review"
    with (
      (out / "logs" / f"{n}_sync.log").open("w") as log,
      contextlib.redirect_stdout(log),
    ):
      try:
        if status == "excluded":
          raise ValueError("已排除")
        b = built[n]
        if (
          b.get("online_key")
          != version_key(index, row, args, profile=source_profile(job.ds, row))
          or not b["state_rrd"]
        ):
          raise ValueError("请先更新在线重建")
        pairs[n], layers[n], windows[n], samples[n] = pair(
          job.ds, row, b, raw / row["batch"], out
        )
        sync[n] = dict(
          sync="speed", offset_s=pairs[n]["offset_s"], corr=pairs[n]["corr"]
        )
      except (ValueError, OSError, KeyError, TypeError, RuntimeError) as exc:
        print(exc)
        pairs[n] = dict(trial=n, status=status, reason=str(exc))
        records.append(dict(trial=n, status=status))
  table(out / "pairing.csv", pairs.values())
  if not layers:
    raise ValueError(f"没有通过核验的同步录制，请查看 {out / 'pairing.csv'}")
  job.progress("固定杆臂与逐条评估", "", 0, len(layers))
  try:
    evaluate_layers(
      out,
      layers,
      sync,
      records,
      cfg.get("calibration") or "auto",
      keep_going=True,
      windows=windows,
    )
  except SystemExit as exc:
    raise ValueError(str(exc)) from exc
  _, results = read_table(out / "summary.csv")
  metrics = diagnostics(out, results, samples, windows)
  selected = archive.read(out / "calibration.json")["trial"]
  (out / "parameters.txt").write_text(
    f"build={build}\nvicon_root={raw}\ncalibration={selected}\n"
  )
  state.update(
    score=str(out),
    result=results,
    pairs=pairs,
    pair_runs=dict.fromkeys(pairs, str(out)),
  )
  ok = metrics.get("passed_holdouts", {}).get("trials", 0)
  return f"标定 {selected} · 独立验证通过 {ok}/{len(pairs) - 1} 条 · 全部配对试次的诊断见 diagnostics.csv"

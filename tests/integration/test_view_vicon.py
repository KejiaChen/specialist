import json
from types import SimpleNamespace

import numpy as np
import pytest
from rerun.chunk import RrdReader
from scripts.process_workbench import view_vicon as view
from specialist_dataset import schema


def poses(clock, xyz):
  return SimpleNamespace(
    kf_times_by_slot={"cam00": clock},
    kf_translations_by_slot={"cam00": xyz},
    kf_rotations_by_slot={"cam00": np.tile(np.eye(3), (len(clock), 1, 1))},
  )


def test_signed_mm_and_original_clock_with_gap(tmp_path):
  clock = np.array([6.52, 6.62, 6.72, 6.82, 6.92])
  run = poses(clock, np.tile([0.003, -0.004, 0.012], (5, 1)))
  times = clock[[0, 1, 3, 4]]
  data = view.compare(run, times, np.zeros((4, 3)), np.full(4, 13.0))
  np.testing.assert_allclose(data.delta, np.tile([3, -4, 12], (4, 1)))
  np.testing.assert_array_equal(data.breaks, [1])
  path = tmp_path / "plot.rrd"
  view.write_layer(path, "session-01", dict(status="pass", trial="001"), data, False)
  rrd = RrdReader(str(path))
  assert rrd.recordings()[0].recording_id == "session-01"
  chunks = rrd.store().stream().filter(content="/comparison/**").to_chunks()
  traces = {}
  gaps = []
  for chunk in chunks:
    batch = chunk.to_record_batch()
    if schema.TIMELINE not in batch.schema.names:
      continue
    if chunk.entity_path == "/comparison":
      gaps.extend(schema.seconds(batch.column(schema.TIMELINE)))
      continue
    np.testing.assert_array_equal(schema.seconds(batch.column(schema.TIMELINE)), times)
    traces[chunk.entity_path] = batch.column("Scalars:scalars").flatten().to_numpy()
  assert len(traces) == 10
  np.testing.assert_allclose(traces["/comparison/error/3D"], 13.0)
  np.testing.assert_allclose(traces["/comparison/delta/ΔY"], -4.0)
  np.testing.assert_allclose(gaps, [6.72])


def test_stale_estimate_cannot_be_substituted():
  run = poses(np.array([1.0, 2.0]), np.zeros((2, 3)))
  with pytest.raises(ValueError, match="关键帧"):
    view.compare(run, np.array([1.01]), np.zeros((1, 3)), np.zeros(1))
  with pytest.raises(ValueError, match="评分误差"):
    view.compare(run, np.array([1.0]), np.ones((1, 3)), np.zeros(1))


def test_online_pinned_build_and_wrong_identity(tmp_path):
  build = tmp_path / "pinned"
  build.mkdir()
  (tmp_path / "parameters.txt").write_text(f"build={build}\n")
  (build / "reconstruction.csv").write_text(
    "trial,estimate,online_key\n001,/a/test.rrd,original\n"
  )
  pair = tmp_path / "pairing.csv"
  pair.write_text("trial,session_id,online_key,status\n001,test,original,pass\n")
  assert view.reconstruction(tmp_path, "001")["estimate"] == "/a/test.rrd"
  pair.write_text("trial,session_id,online_key,status\n001,test,new,pass\n")
  with pytest.raises(ValueError, match="版本"):
    view.reconstruction(tmp_path, "001")


def test_rejected_uses_window_and_keeps_scale(tmp_path, monkeypatch):
  t = np.arange(21) / 20
  xyz = np.column_stack((t, t**2, np.sin(t)))
  run = poses(t, xyz)
  lever = np.array([0.04, -0.06, 0.1])
  angle = t * 2
  rot = run.kf_rotations_by_slot["cam00"]
  rot[:, 0, 0] = rot[:, 1, 1] = np.cos(angle)
  rot[:, 1, 0] = np.sin(angle)
  rot[:, 0, 1] = -np.sin(angle)
  marker = xyz + rot @ lever
  body = SimpleNamespace(times=t, positions=1.1 * marker + [1, 2, 3])
  monkeypatch.setattr(view, "recording", lambda *_: None)
  monkeypatch.setattr(
    view.score, "read_mocap_layer", lambda _path: {"specialist1": body}
  )
  calibration = dict(
    trial="001",
    device_frame="cam00/body",
    to_body="specialist1",
    lever_m=lever.tolist(),
  )
  (tmp_path / "calibration.json").write_text(json.dumps(calibration))
  result = dict(
    trial="002",
    status="scale_rejected",
    stage="holdout",
    calibration_trial="001",
    full_frames="15",
  )
  row = dict(estimate="xyz.rrd", state_start_s="0.15", state_end_s="0.85")
  data = view.compare(run, *view.diagnostic(tmp_path, result, row, run))
  np.testing.assert_array_equal(data.times, t[3:18])
  assert data.error.max() > 30
  expected = view.score._align(marker[3:18], body.positions[3:18], with_scale=False)
  np.testing.assert_allclose(data.error, expected.ate_mm)
  assert not (tmp_path / "scores").exists()


def test_saved_score_without_video(tmp_path, monkeypatch):
  (tmp_path / "summary.csv").write_text(
    "trial,status,stage,full_frames\n001,pass,candidate,3\n"
  )
  estimate = tmp_path / "estimate" / "original.rrd"
  (tmp_path / "reconstruction.csv").write_text(f"trial,estimate\n001,{estimate}\n")
  (tmp_path / "scores").mkdir()
  times = np.arange(3) + 2.0
  np.savez(
    tmp_path / "scores/001_candidate.npz",
    times=times,
    poses=np.tile(np.eye(4), (3, 1, 1)),
    ate_mm=np.zeros(3),
  )
  monkeypatch.setattr(view, "recording", lambda *_: None)
  monkeypatch.setattr(
    view, "read_keyframe_poses", lambda _path: poses(times, np.zeros((3, 3)))
  )
  with view.comparison_url(tmp_path, "001", tmp_path) as url:
    assert url.startswith("rerun+http://127.0.0.1:")
    assert "segment_id=original" in url and "video_time@+2s" in url
    assert (tmp_path / "comparison.rbl").stat().st_size
    assert (tmp_path / "comparison.rrd").stat().st_size

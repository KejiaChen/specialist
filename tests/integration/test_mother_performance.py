"""Regression checks for bounded work and fail-closed mother exports."""

import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from scripts.process_workbench import meta_package as package
from scripts.process_workbench import meta_states as states
from scripts.process_workbench import online_base, online_mother, tactile_alignment
from scripts.process_workbench import workbench_jobs as jobs
from scripts.process_workbench.image_config import ONLINE, SD57_MODE


def test_copy_digest_reused_only_for_verified_input(tmp_path, monkeypatch):
  stage = tmp_path / "stage"
  stage.mkdir()
  source = tmp_path / "samples.mjpg"
  body = b"abcd" * 300_001
  source.write_bytes(body)
  digest = hashlib.sha256(body).hexdigest()
  copies = package.VerifiedCopies({source: digest})
  copies.copy(source, stage / "samples.mjpg")
  (stage / "other").write_bytes(b"new")
  hashed = []
  hash_stream = hashlib.file_digest

  def track(stream, algorithm):
    hashed.append(Path(stream.name).name)
    return hash_stream(stream, algorithm)

  monkeypatch.setattr(hashlib, "file_digest", track)
  package.write_checksums(stage, copies)
  assert hashed == ["other"]
  assert (stage / "samples.mjpg").read_bytes() == body
  assert (stage / "SHA256SUMS").read_text().splitlines() == [
    f"{hashlib.sha256(b'new').hexdigest()}  other",
    f"{digest}  samples.mjpg",
  ]
  source.write_bytes(b"x" * len(body))
  with pytest.raises(ValueError, match="SHA-256"):
    copies.copy(source, stage / "later")


@pytest.mark.parametrize("missing", [False, True])
def test_reject_changed_or_missing_copy(tmp_path, missing):
  source, stage = tmp_path / "src", tmp_path / "stage"
  source.write_bytes(b"source")
  stage.mkdir()
  dest = stage / "copy"
  copies = package.VerifiedCopies({source: hashlib.sha256(b"source").hexdigest()})
  copies.copy(source, dest)
  if missing:
    dest.unlink()
  else:
    source.write_bytes(b"edited")
    source.replace(dest)
  with pytest.raises(ValueError, match="复制后文件"):
    package.write_checksums(stage, copies)


def test_mother_progress_limits_saves_and_tracks_latest_state(monkeypatch):
  job = object.__new__(jobs.Job)
  job.state = {}
  job.save = Mock()
  clock = Mock(return_value=20.0)
  monkeypatch.setattr(jobs.time, "monotonic", clock)
  for i in range(50):
    job.mother_progress("导出母集", str(i), i, 100)
  assert job.save.call_count == 1
  assert job.state["done"] == 49
  clock.return_value = 22.1
  job.mother_progress("导出母集", "51", 50, 100)
  job.mother_progress("下一阶段", "1", 0, 2)
  job.mother_progress("下一阶段", "", 2, 2)
  assert job.save.call_count == 4 and job.state["done"] == 2
  job.progress("其他任务", "", 1, 3)
  assert job.save.call_count == 5


def test_trial_scoped_recording_cache(monkeypatch, tmp_path):
  get_table = Mock(side_effect=lambda *_: object())
  monkeypatch.setattr(states.Recording, "series", get_table)
  monkeypatch.setattr(
    states.Recording, "__init__", lambda rec, path: setattr(rec, "path", path)
  )
  monkeypatch.setattr(states.Recording, "__exit__", Mock())
  monkeypatch.setattr(states, "check_session", Mock())

  def validate(rec, row, fmt):
    return None, rec.series("/image"), None, None

  monkeypatch.setattr(states, "inspect_recording", validate)
  for trial in ("001", "002"):
    row = dict(state_rrd=str(tmp_path / trial), trial=trial)
    with states.ExportRecording(Path(row["state_rrd"])) as rec:
      images = rec.checked_times(row, ONLINE)
      assert rec.series("/image") is images
      assert rec.series("/image") is images
    assert not rec._tables
  assert get_table.call_count == 2


def test_nearest_and_causal_share_one_tactile_index(tmp_path):
  clip = tmp_path / "001"
  (clip / "x3").mkdir(parents=True)
  window = dict(
    mode=SD57_MODE,
    ok=True,
    start_ns=100,
    stop_ns=140,
    streams=dict(x3=dict(first_frame=0, last_frame=1, frames=2)),
    sd_imu=dict(calibration=dict(mode=SD57_MODE, tactile_center_add_ns=2)),
  )
  (clip / "window.json").write_text(json.dumps(window))
  (clip / "x3/frames.csv").write_text(
    "frame,exposure_center_pi_ns,duration_s\n0,110,0.003\n1,130,0.003\n"
  )
  (clip / "center_matches.csv").write_text(
    "frame,exposure_center_pi_ns,valid,frame_0013,frame_0014,delta_ms_0013,delta_ms_0014\n"
    "0,110,1,1,1,0.000002,0.000002\n1,130,1,2,2,-0.000003,-0.000003\n"
  )
  data = {
    s: [dict(frame=i, pi_ns=t, error=0, bytes=9) for i, t in enumerate([100, 110, 125])]
    for s in online_mother.SENSORS
  }
  # There are deliberately no frames.csv files on disk.
  w, _, ns, params = online_base.read_clip(clip, tactile_rows=data)
  result = tactile_alignment.causal_columns(
    clip,
    online_mother.SENSORS,
    ns,
    w,
    params["tactile_center_add_ns"],
    tactile_rows=data,
  )
  for sensor in online_mother.SENSORS:
    np.testing.assert_array_equal(result["frame_" + sensor], [0, 2])
  data["0013"][1]["pi_ns"] += 10
  with pytest.raises(ValueError, match="匹配表不一致"):
    online_base.read_clip(clip, tactile_rows=data)

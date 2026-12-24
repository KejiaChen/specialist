"""Time-only pairing, deferred evaluation and cache invalidation."""

import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from specialist.loader import audio_markers
from specialist.loader.source_cache import raw_sha256

ROOT = Path(__file__).resolve().parents[2]


def test_marker_and_hash_cache_invalidates_even_with_same_size_and_mtime(
  tmp_path, monkeypatch
):
  monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
  source = tmp_path / "test.insv"
  source.write_bytes(b"old")
  time = source.stat().st_mtime_ns
  calls = []

  def detect(path):
    calls.append(path.read_bytes())
    return [
      dict(type="start", onset_s=0.2, time_s=1.2),
      dict(type="end", onset_s=4.1, time_s=5.1),
    ]

  monkeypatch.setattr(audio_markers, "video_markers", detect)
  for _ in range(2):
    timing = audio_markers.video_marker_timing(source)
    assert timing.window == (1.2, 5.1)
    assert timing.pairing_window == (1.2, 4.1)
    assert raw_sha256(source) == hashlib.sha256(b"old").hexdigest()
  assert calls == [b"old"]
  replacement = tmp_path / "new.insv"
  replacement.write_bytes(b"new")
  os.utime(replacement, ns=(time, time))
  replacement.replace(source)
  audio_markers.video_marker_timing(source)
  assert calls == [b"old", b"new"]
  assert raw_sha256(source) == hashlib.sha256(b"new").hexdigest()


def test_pairing_defers_track_and_preserves_time_map(tmp_path, monkeypatch):
  monkeypatch.syspath_prepend(str(ROOT / "scripts"))
  import pair_trials
  import score_mocap
  import vicon_tracks
  from publish_pairing import read_rows

  # One rigid body, identical motion, X3 starts 3.16 seconds before Vicon.
  raw = tmp_path / "single/raw"
  trial = "trial_261216_001"
  video = raw / "x3" / trial
  video.mkdir(parents=True)
  for lens in ("00", "10"):
    (video / f"x_{lens}_001.insv").write_bytes(b"lens")
  source = raw / "vicon/test_261216_001.csv"
  source.parent.mkdir()
  t = np.arange(250) * 0.04
  xyz = np.random.default_rng(20).normal(size=(len(t), 3)).cumsum(axis=0)
  source.write_text(
    "Time,位置 - specialist1,,,旋转 (轴角) - specialist1,,\n"
    ",TX,TY,TZ,RX,RY,RZ\nSeconds,mm,mm,mm,°,°,°\n"
    + "".join(f"{s},{x},{y},{z},0,0,0\n" for s, (x, y, z) in zip(t, xyz, strict=True))
  )
  root = tmp_path / "single/processed" / trial
  base = root / "base/s.rrd"
  estimate = root / "estimate/s.rrd"
  poses = SimpleNamespace(
    slots=["cam00"],
    kf_times_by_slot={"cam00": t + 3.16},
    kf_translations_by_slot={"cam00": xyz / 1000},
    kf_rotations_by_slot={"cam00": np.repeat(np.eye(3)[None], len(t), axis=0)},
  )
  monkeypatch.setattr(pair_trials, "checked_base", lambda *_a, **_k: base)
  monkeypatch.setattr(pair_trials, "select_estimate", lambda *_a: estimate)
  monkeypatch.setattr(pair_trials, "read_keyframe_poses", lambda _p: poses)
  monkeypatch.setattr(vicon_tracks, "base_tag_ids", lambda _p: {"cam00": 1})
  timing = audio_markers.AudioTiming(3.5, (4.5, 13.0), 12.0)
  session = SimpleNamespace(audio_marker_timing=lambda _: timing, close=lambda: None)
  monkeypatch.setattr(pair_trials, "SessionRecording", lambda _p: session)
  output = tmp_path / "pair"

  def attempt(key):
    run = output / f"run_{key}"
    (run / "logs").mkdir(parents=True)
    assert pair_trials.main(tmp_path, run, "", "", "0.75", "audio", "001") == 0
    return read_rows(output / "summary.csv")["001"]

  assert attempt("missing")["status"] == "needs_estimate"
  assert not root.exists()
  base.parent.mkdir(parents=True)
  row = attempt("ready")
  assert row["status"] == "pass"
  assert row["audio_offset_s"] == "+0.34000"
  assert row["offset_s"] == "-3.16000"
  assert float(row["overlap_fraction"]) == pytest.approx(1)
  assert not (output / "motive_csv").exists()
  assert not (output / "paired_mocap").exists()
  target = tmp_path / "aligned.rrd"
  vicon_tracks.materialize(row, source.parent, estimate, target)
  body = score_mocap.read_mocap_layer(target)["specialist1"]
  np.testing.assert_allclose(body.times, t + 3.16, atol=1e-9, rtol=1e-15)
  np.testing.assert_allclose(body.positions, xyz / 1000)
  assert score_mocap.read_body_slots(target, ["cam00"]) == {"specialist1": "cam00"}
  # A rejected fit must not terminate the process or corrupt the next score.
  import align_right_batch

  for folder in ("logs", "scores"):
    (tmp_path / folder).mkdir()
  monkeypatch.setattr(score_mocap, "read_keyframe_poses", lambda _p: poses)
  monkeypatch.setattr(
    align_right_batch, "run", lambda *_a: pytest.fail("child process")
  )
  poses.kf_translations_by_slot["cam00"] *= 2
  rejected, _, scale = align_right_batch.score_trial(
    estimate, target, tmp_path, "001", "holdout", np.zeros(3), timing.window
  )
  assert scale == "0.500" and not rejected.exists()
  poses.kf_translations_by_slot["cam00"] /= 2
  accepted, _, scale = align_right_batch.score_trial(
    estimate, target, tmp_path, "002", "holdout", np.zeros(3), timing.window
  )
  assert not scale
  with np.load(accepted) as data:
    assert np.max(data["ate_mm"]) < 1e-5
    assert timing.end_onset_s < data["times"][-1] <= timing.window[1]

  source.write_text(source.read_text() + "\n")
  with pytest.raises(ValueError, match="重新配对"):
    vicon_tracks.materialize(row, source.parent, estimate, tmp_path / "fail.rrd")
  assert not (tmp_path / "fail.rrd").exists()

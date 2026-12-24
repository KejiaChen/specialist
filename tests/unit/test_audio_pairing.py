from dataclasses import replace

import numpy as np
import pytest
from scripts import convert_mocap as sync
from scripts.publish_pairing import read_rows

from specialist.loader.audio_markers import AudioTiming
from specialist.record.base import imu_chunks, write_base_recording
from tests.record_fixtures import synthetic_insv


def test_audio_window_precedes_gyro_filter_and_preserves_session_clock(tmp_path):
  t = np.arange(300) / 100
  gyro = np.zeros((len(t), 3))
  gyro[:, 0] = np.where((t >= 1) & (t <= 2), 1, 50)
  insv = replace(synthetic_insv(), imu_timestamps=t, gyro=gyro, accel=gyro * 0)
  base = tmp_path / "session.rrd"
  write_base_recording(base, "session", [], imu_chunks("cam00", insv, 0, (0, 3)))
  profile = sync.gyro_profile(base, "cam00", (1, 2))
  assert profile is not None
  np.testing.assert_allclose(profile.times, np.arange(10, 21) / 10)
  np.testing.assert_allclose(profile.values, 1)


def test_linear_speed_uses_only_intervals_with_both_endpoints_in_window(monkeypatch):
  times = np.arange(20, dtype=float)
  positions = np.zeros((20, 3))
  positions[:, 0] = times**2
  poses = sync.KeyframePoses(["cam00"], {"cam00": times}, {}, {"cam00": positions})
  captured = {}

  def inspect(captures, mocaps, fraction, *, offset_origin_s):
    assert fraction == 0.75
    assert offset_origin_s == 4.0
    captured.update(captures)
    return {}

  monkeypatch.setattr(sync, "pair_bodies", inspect)
  # Use a frame exactly at each boundary. The end tone starts at t=11.
  timing = AudioTiming(4.0, (5.0, 12.0), end_onset_s=11.0)
  sync.pair_linear_speed(
    {},
    poses,
    capture_window=timing.pairing_window,
    offset_origin_s=timing.start_onset_s,
  )
  np.testing.assert_allclose(captured["cam00"].times, [5.5, 6.5, 7.5, 8.5, 9.5])
  np.testing.assert_allclose(captured["cam00"].values, [11, 13, 15, 17, 19])


def test_correlation_excludes_unrecorded_motion_on_both_sides():
  x = sync.Profile("X3", np.arange(6.0), np.array([200.0, 3.0, 1.0, 7.0, 4.0, 999.0]))
  y = sync.Profile("Vicon", np.arange(4.0), np.array([3.0, 1.0, 7.0, 4.0]))
  corr = sync.correlator(x, y)
  assert corr(-1.0, 1.0) == pytest.approx(1)
  assert corr(3.0, 1.0) == -1  # only one shared sample
  assert corr(4.0, 1.0) == -1
  assert sync.correlator(replace(x, values=np.ones(6)), y)(-1, 1) == -1


@pytest.mark.parametrize("start_offset", [-2.0, -0.42, 0.0, 0.52, 2.0])
def test_search_is_on_the_start_tone_grid_including_both_limits(start_offset):
  # Session offsets can be much larger than 2 s when recording began early.
  onset = 7.135
  t = np.arange(501) * 0.02
  speed = np.random.default_rng(42).random(len(t))
  x = sync.Profile("X3", t + onset + 1, speed)
  y = sync.Profile("Vicon", t + 1 + start_offset, speed)
  result = sync.scan_offset(x, y, offset_origin_s=onset)
  assert result.ok
  assert result.vicon_time(onset) == pytest.approx(start_offset)
  assert result.corr == pytest.approx(1)
  np.testing.assert_allclose(sync.session_times(y.times, result), x.times)


@pytest.mark.parametrize("duration,limit", [(10.0, 2.0), (4.0, 1.0), (4.03, 1.0)])
def test_only_eligible_grid_points_can_compete(monkeypatch, duration, limit):
  # With equal lengths the 75% overlap permits offsets up to duration / 4.
  times = np.linspace(0, duration, 100)
  profile = sync.Profile("motion", times, times)
  tested = []

  def evaluate(offset, rate):
    tested.append(offset)
    return 1.0 if offset == 0 else 0.1

  monkeypatch.setattr(sync, "correlator", lambda *_: evaluate)
  assert sync.scan_offset(profile, profile).ok
  ticks = round(limit / 0.02)
  np.testing.assert_allclose(tested, np.arange(-ticks, ticks + 1) * 0.02)


def test_no_shift_can_reach_required_coverage():
  times = np.arange(9.0)
  x = sync.Profile("X3", times + 5, times)
  y = sync.Profile("Vicon", times, times)
  assert not sync.scan_offset(x, y).ok


def test_old_pairing_rows_are_full_recording(tmp_path):
  ledger = tmp_path / "summary.csv"
  ledger.write_text("trial,session_id,status,signal,offset_s,corr\n018,s,review,,,\n")
  assert read_rows(ledger)["018"]["pairing_window"] == "full"


def test_onset_offset_includes_clock_shift_and_preserves_session_offset():
  timing = AudioTiming(2.80, (3.80, 19.36), end_onset_s=18.38).shifted(0.10)
  assert timing.window == pytest.approx((3.90, 19.46))
  assert timing.pairing_window == pytest.approx((3.90, 18.48))
  clock = sync.SyncResult(0.99, -2.56822, 1.0, 0.99, 0.5)
  assert clock.vicon_time(timing.start_onset_s) == pytest.approx(0.33178)
  assert clock.offset == -2.56822
  late = replace(clock, offset=-11.21122)
  assert late.vicon_time(timing.start_onset_s) == pytest.approx(-8.31122)


def test_empty_motion_window_only_prevents_pairing():
  timing = AudioTiming(0.1, (1.0, 1.95), end_onset_s=1.0)
  assert timing.window == (1.0, 1.95)
  with pytest.raises(ValueError, match="没有可配对"):
    _ = timing.pairing_window


def test_old_audio_rows_do_not_invent_an_onset(tmp_path):
  ledger = tmp_path / "summary.csv"
  ledger.write_text(
    "trial,session_id,status,signal,offset_s,corr,pairing_window\n"
    "063,s,pass,speed,-11.21122,0.573,audio\n"
  )
  row = read_rows(ledger)["063"]
  assert row["offset_s"] == "-11.21122"
  assert row["start_onset_s"] == row["audio_offset_s"] == ""


def test_signed_audio_offset_in_workbench_and_ledger(tmp_path):
  from scripts.process_workbench.specialist_workbench import offset_display

  ledger = tmp_path / "summary.csv"
  ledger.write_text(
    "trial,session_id,status,signal,offset_s,corr,pairing_window,start_onset_s,audio_offset_s\n"
    "001,s,pass,speed,-3.95676,0.921,audio,4.26,+0.30324\n"
    "003,r,review,,,,audio,1.58,\n"
    "063,t,pass,speed,-11.21122,0.573,audio,2.9,-8.31122\n"
  )
  rows = read_rows(ledger)
  assert offset_display(rows["001"], True) == "+0.30324"
  assert offset_display(rows["003"], True) == "—"
  assert offset_display(rows["063"], True) == "-8.31122"
  assert offset_display(rows["063"], False) == "-11.21122"

"""The capture ledger and marker reconciliation must never renumber another trial."""

from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


@pytest.fixture
def capture(tmp_path):
  from scripts.record_workbench.x3_session import Session

  s = Session(tmp_path, 48)
  yield s
  s.db.close()


def test_stable_ids_and_pedal_transitions(capture, tmp_path):
  from scripts.record_workbench.x3_session import Session, read_events, session_lock

  with session_lock(tmp_path):
    with pytest.raises(ValueError, match="另一个"):
      with session_lock(tmp_path):
        pass
    assert capture.event("start") == 48
    with pytest.raises(ValueError):
      capture.event("start")
    capture.event("end", 48)
    assert capture.event("start") == 49
    (tmp_path / "current").symlink_to("published")
    capture.event("exclude", 48)
    assert not (tmp_path / "current").is_symlink()
    assert capture.rows()[-1]["end_ns"] is None
    capture.event("discard_end", 49)
    with pytest.raises(ValueError):
      capture.event("discard_end", 49)
    capture.event("restore", 49)
    other = Session(tmp_path)
    assert other.id == capture.id
    assert other.event("start") == 50
    assert [r["excluded"] for r in other.rows()] == [1, 0, 0]
    events = read_events(tmp_path)
    assert events[-1]["session_id"] == capture.id
    assert [r["kind"] for r in read_events(tmp_path, events[-3]["seq"])] == [
      "restore",
      "start",
    ]
    other.db.close()


def test_multitrial_missing_audio_and_cross_volume(capture):
  from scripts.record_workbench.x3_export import windows

  rows = [
    dict(trial=n, start_ns=s * 10**9, end_ns=e * 10**9, excluded=(n == 48))
    for n, s, e in [(48, 0, 10), (49, 19, 35), (50, 42, 56), (51, 81, 115)]
  ]

  def marker(kind, t, source="a"):
    return dict(type=kind, time=t + 12.0, local=t, source=source)

  markers = [
    marker("start", 0.95),
    marker("end", 10.95),
    marker("start", 19.95),
    marker("start", 42.95),
    marker("end", 56.95),
    marker("start", 81.95),
    marker("end", 115.95, "b"),
  ]
  results = windows(rows, markers, 0.4)
  assert [r["status"] for r in results] == ["excluded", "review", "ready", "review"]
  assert results[2]["task_window_s"] == [42.95, 56.95]


def test_identical_repeated_tasks_cannot_claim_one_observed_pair(capture):
  from scripts.record_workbench.x3_export import assignments

  expected = [("start", 1), ("end", 5), ("start", 11), ("end", 15)]
  found = [dict(type="start", time=21), dict(type="end", time=25)]
  assert assignments(expected, found, 0.4) == [None] * 4


def test_two_pairs_in_recorded_audio(tmp_path, monkeypatch):
  import subprocess

  from specialist.loader.audio_markers import video_markers
  from specialist.loader.audio_sync import resolve_ffmpeg

  repo = SCRIPTS.parent
  args = [
    resolve_ffmpeg(),
    "-v",
    "error",
    "-f",
    "lavfi",
    "-i",
    "color=size=48x48:rate=30:duration=6",
  ]
  for sound in ["start", "end", "start", "end"]:
    wav = next((repo / "assets/audio").glob(f"x3-{sound}*.wav"))
    args.extend(["-i", str(wav)])
  filters = ";".join(
    f"[{i + 1}:a]adelay={t}[a{i}]" for i, t in enumerate([200, 1800, 3100, 4900])
  )
  output = tmp_path / "tones.mp4"
  subprocess.run(
    [
      *args,
      "-filter_complex",
      filters + ";[a0][a1][a2][a3]amix=inputs=4[a]",
      "-map",
      "0:v",
      "-map",
      "[a]",
      "-c:v",
      "libx264",
      "-c:a",
      "aac",
      str(output),
    ],
    check=True,
  )
  found = video_markers(output)
  assert [m["type"] for m in found] == ["start", "end"] * 2
  assert [m["time_s"] for m in found] == pytest.approx(
    [1.15, 2.75, 4.05, 5.85], abs=0.04
  )

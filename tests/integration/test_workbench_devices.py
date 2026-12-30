"""Device selection, backwards compatibility and SD57 timing. No device or reconstruction."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from scripts.process_workbench import capture_devices as capture
from scripts.process_workbench import online_archive as archive
from scripts.process_workbench import online_timing as timing
from scripts.process_workbench import workbench_jobs as jobs
from scripts.process_workbench.image_config import SD57_MODE

DAY = "20261229"
NAME = "live_20261229_160000_000001"
PAIR = dict(x3="offline", tactile="pi")


def test_capture_routes_and_legacy_configs(tmp_path):
  for x3 in ("offline", "pi"):
    assert not capture.joint(dict(x3=x3))
    assert not capture.joint(dict(x3=x3, vicon="local"))
    with pytest.raises(ValueError, match="只能通过树莓派保存"):
      capture.joint(dict(x3=x3, tactile="offline"))
    assert capture.joint(dict(x3=x3, tactile="pi"))
  for invalid in ({}, {"tactile": "pi"}, {"x3": "other"}, dict(PAIR, vicon="pi")):
    with pytest.raises(ValueError):
      capture.joint(invalid)
  cfg = dict(jobs.DEFAULT, date=DAY, x3_only=True)
  jobs.validate(dict(cfg, devices={"x3": "offline"}))
  jobs.validate(dict(cfg, boundary="hold-tap"))
  with pytest.raises(ValueError, match="批次类型"):
    jobs.validate(dict(cfg, devices=PAIR))
  with pytest.raises(ValueError, match="Vicon"):
    jobs.validate(dict(cfg, devices=dict(x3="offline", vicon="local")))
  offline = dict(cfg, devices=dict(x3="offline", tactile="offline"))
  with pytest.raises(ValueError, match="只能通过树莓派保存"):
    jobs.validate(dict(offline, tactile_source=str(tmp_path)))
  assert not capture.continuous(dict(cfg, online=True))
  assert capture.continuous(dict(cfg, online=True, local_realign=True))
  assert capture.continuous(dict(cfg, online=True, devices=PAIR))
  assert not capture.continuous(dict(cfg, online=True, devices=dict(PAIR, x3="pi")))
  assert not capture.continuous(cfg)


def test_vicon_is_local_and_opt_in_for_new_pi_tasks(tmp_path, monkeypatch):
  monkeypatch.setattr(jobs, "online_vicon_root", lambda _: tmp_path)
  (tmp_path / NAME).mkdir()
  (tmp_path / NAME / f"{NAME}_001.sync.json").touch()
  state = dict(rows=[dict(batch=NAME, clip="001", excluded=False)])
  assert jobs.has_online_vicon({}, state)
  assert not jobs.has_online_vicon(dict(devices=PAIR), state)
  assert jobs.has_online_vicon(dict(devices=dict(PAIR, vicon="local")), state)


def test_new_task_picker_and_round_trip(tmp_path, monkeypatch):
  tk = pytest.importorskip("tkinter")
  from scripts.process_workbench import specialist_workbench as ui

  try:
    root = tk.Tk()
  except tk.TclError:
    pytest.skip("Tk requires a display")
  monkeypatch.setattr(ui, "PREFS", tmp_path / "prefs.json")
  monkeypatch.setattr(ui, "DATASETS", tmp_path)
  monkeypatch.setattr(jobs, "local_volumes", lambda: {tmp_path: tmp_path.stat().st_dev})
  monkeypatch.setattr(ui.simpledialog, "askstring", lambda *_a, **_kw: "demo")
  monkeypatch.setattr(
    ui.messagebox, "showerror", lambda _, msg, **_kw: pytest.fail(msg)
  )
  monkeypatch.setattr(archive, "DEFAULT_SOURCE", tmp_path / "data")
  monkeypatch.setattr(ui.LocalImport, "scan_pi", Mock(side_effect=AssertionError))

  def dialog(cls):
    return next(w for w in root.winfo_children() if isinstance(w, cls))

  try:
    app = ui.Workbench(root)
    root.update_idletasks()
    app.new()
    first = dialog(ui.DeviceDialog)
    assert first.choices() == PAIR
    for key, text in (("tactile", "通过树莓派保存"), ("vicon", "本机保存")):
      (label,) = first.controls[key]
      assert label.winfo_class() == "TLabel" and label.cget("text") == text
    assert len(first.controls["x3"]) == 2
    first.controls["x3"][1].invoke()
    assert first.choices() == dict(PAIR, x3="pi")
    first.controls["x3"][0].invoke()
    assert first.method.cget("text") == capture.CONTINUOUS
    first.active["x3"].set(False)
    assert first.next.instate(["disabled"])
    first.active["x3"].set(True)
    first.active["vicon"].set(True)
    first.next.invoke()
    online = dialog(ui.LocalImport)
    assert not online.direct.get()
    assert online.cfg["devices"] == dict(PAIR, vicon="local")
    online.destroy()
    assert not (tmp_path / "demo").exists()
    app.new()
    first = dialog(ui.DeviceDialog)
    first.active["tactile"].set(False)
    assert first.controls["tactile"][0].instate(["disabled"])
    assert first.choices() == {"x3": "offline"}
    first.active["tactile"].set(True)
    assert first.choices() == PAIR and first.controls["tactile"][0].instate(
      ["!disabled"]
    )
    first.active["tactile"].set(False)
    assert capture.AUDIO in first.method.cget("text")
    first.active["vicon"].set(True)
    first.next.invoke()
    paired = dialog(ui.Settings)
    assert not paired.x3_only.get() and paired.devices["vicon"] == "local"
    paired.destroy()
    app.new()
    first = dialog(ui.DeviceDialog)
    first.active["tactile"].set(False)
    first.next.invoke()
    offline = dialog(ui.Settings)
    assert offline.x3_only.get() and offline.var["boundary"].get() == "audio"
    offline.var["date"].set(DAY)
    offline.save()
    assert app.cfg["devices"] == {"x3": "offline"}
    assert not app.cfg.get("online")
    app.edit()
    dialog(ui.Settings).save()
    assert jobs.load(jobs.location(app.ds) / "config.json") == app.cfg
    with pytest.raises(ValueError, match="不能覆盖"):
      jobs.save_settings(app.ds, dict(app.cfg, devices={"x3": "pi"}))
    inp = archive.DEFAULT_SOURCE / "raw" / NAME
    inp.mkdir(parents=True)
    jobs.write_json(
      inp / "session.json",
      dict(mode=SD57_MODE, started_local="2026-12-29T16:00:00+08:00"),
    )
    with pytest.raises(ValueError, match="录制方式"):
      archive.validate_capture(dict(online=True, devices=dict(PAIR, x3="pi")), inp)
    app.new()
    dialog(ui.DeviceDialog).next.invoke()
    online = dialog(ui.LocalImport)
    online.name.set("joint")
    monkeypatch.setattr(app, "start", Mock())
    online.save()
    app.start.assert_called_once_with("check")
    assert app.cfg["online"] and app.cfg["devices"] == PAIR
    assert capture.CONTINUOUS in app.params.cget("text")
  finally:
    root.destroy()


def test_clock_does_not_use_neighbor_offsets_or_stop_audio(monkeypatch):
  from scripts.pi_sd57 import sd57_sync
  from scripts.process_workbench.sd57_clock import MediaClock, Query

  qs = [
    Query(i * 1000, i * 10**9 + 999_000, i * 10**9 + 1_001_000) for i in range(1, 25)
  ]
  clock = MediaClock(qs)
  assert clock.pi(500_000) is None
  assert clock.pi(9_000_000) == 9_001_000_000
  assert clock.pi(25_000_000) is None
  tones = [dict(hz=1000, start_ns=9_101_000_000 + i * 600_000_000) for i in range(2)]
  bands = Mock(return_value={1: object(), 2: object()})
  monkeypatch.setattr(sd57_sync, "bands", bands)
  monkeypatch.setattr(
    sd57_sync, "onset", lambda _, t=None: (100 if t is None else t, 1)
  )
  cue = sd57_sync.start_pair("lens", dict(cue=dict(tones=tones)))
  bands.assert_called_once_with("lens", 1000, 0, 10)
  anchor = clock.anchor(cue, (10_005_000, 0.010), 8 * 10**9, 18 * 10**9)
  assert anchor["sd_to_camera_us"] == -1_000_000
  assert anchor["holdout_p95_ms"] == 0
  assert not any("stop" in key for key in anchor)
  with pytest.raises(ValueError, match="验证点不足"):
    clock.anchor(cue, (10_005_000, 0.010), 8 * 10**9, 9 * 10**9)


def test_timing_cannot_replace_archive_or_reuse_stale_results(tmp_path):
  from scripts.process_workbench.online_reconstruction import version_key

  cfg = dict(online=True, devices=PAIR)
  key = {"files_hash": "raw", "recordings_hash": "transfer"}
  rows = [
    dict(trial=k, batch=NAME, clip=k, frames=200, excluded=False, start_ns=1, stop_ns=2)
    for k in ("001", "002")
  ]
  index = dict(rows=rows, batches={NAME: key})
  assert timing.processing_index(tmp_path, dict(online=True), index) is index
  assert (
    timing.processing_index(tmp_path, dict(online=True, local_realign=True), index)
    is index
  )
  folder = tmp_path / timing.BASE / NAME
  (folder / "001/x3").mkdir(parents=True)
  for file in timing.TABLES:
    (folder / "001" / file).write_text("generated")
  (folder / "timing.json").write_text(
    json.dumps(
      dict(
        source=key,
        clips={
          "001": dict(frames=199, files=timing.hashes(folder / "001")),
          "002": dict(error="No verified start pair"),
        },
      )
    )
  )
  effective = timing.processing_index(tmp_path, cfg, index, verify=True)
  first, bad = effective["rows"]
  assert first["frames"] == 199 and bad["excluded"] and bad["issue"]
  assert rows[0]["frames"] == 200 and not rows[1]["excluded"]
  assert timing.timing_folder(tmp_path, first) == folder / "001"
  args = SimpleNamespace(anchor_ids="0,1,2", anchor_size="0.100")
  assert version_key(index, first, args) != version_key(index, rows[0], args)
  (folder / "001/center_matches.csv").write_text("changed")
  with pytest.raises(ValueError, match="对齐结果已改变"):
    timing.processing_index(tmp_path, cfg, index, verify=True)


def test_joint_archive_uses_derived_rows_and_preserves_failed_inputs(
  tmp_path, monkeypatch
):
  """A failed start is visible and never enables a cleanup request."""
  cfg = dict(
    jobs.DEFAULT,
    online=True,
    x3_only=True,
    date=DAY,
    devices=PAIR,
    batch=NAME,
    sources=[str(tmp_path / "local")],
  )
  ds = tmp_path / "dataset"
  run = ds / "single/workbench/test"
  run.mkdir(parents=True)
  jobs.write_json(run / "config.json", cfg)
  job = jobs.Job(ds, run, -1)
  key = {"files_hash": "raw", "recordings_hash": "original"}
  records = [
    dict(
      trial=k,
      batch=NAME,
      clip=k,
      start_ns=100,
      stop_ns=200,
      frames=8,
      excluded=False,
      archived=True,
    )
    for k in ("001", "002")
  ]
  index = dict(version=1, date=DAY, batches={NAME: key}, rows=records)
  record = {"receipt": {"bytes": 10, "episodes": 2}}
  monkeypatch.setattr(archive, "inspect_batch", lambda *_: (index, record, {}, True))
  monkeypatch.setattr(
    archive, "save_batch", lambda *_: jobs.write_json(ds / archive.INDEX, index)
  )

  def compute(_raw, _rows, source, dest, _progress):
    (dest / "001/x3").mkdir(parents=True)
    for f in timing.TABLES:
      (dest / "001" / f).write_text("table")
    jobs.write_json(
      dest / "timing.json",
      dict(
        source=source,
        clips={
          "001": dict(frames=7, files=timing.hashes(dest / "001")),
          "002": dict(error="No verified start pair"),
        },
      ),
    )

  monkeypatch.setattr(timing, "compute", compute)
  job.execute("check")
  assert job.state["prepared"] and not job.state["archived"]
  assert not (ds / timing.BASE).exists()
  assert "1 / 2" in job.execute("archive")
  assert job.state["archived"] and not job.state.get("cleanup_key")
  assert job.state["rows"][0]["frames"] == 7 and job.state["rows"][1]["excluded"]
  assert "No verified start pair" in (run / "mapping.csv").read_text()
  assert archive.ledger(ds, DAY) == index


def test_append_keeps_already_aligned_media_on_original_timeline(tmp_path):
  index = {
    "batches": {NAME: {"kind": "local_realign_v1"}},
    "rows": [dict(batch=NAME, clip="001", frames=9)],
  }
  cfg = dict(online=True, aligned_origin=True)
  assert capture.continuous(cfg)
  assert timing.processing_index(tmp_path, cfg, index, create=pytest.fail) == index

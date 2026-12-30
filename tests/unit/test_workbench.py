import csv
import json
from pathlib import Path

import pytest


def test_recorder_details_from_task_and_legacy_day(tmp_path):
  from scripts.process_workbench.workbench_archive import recorder_details

  ds = tmp_path / "dataset"
  day = tmp_path / "2026-12-14"
  task = day / "Pick_Drop_2026_1214_01"
  task.mkdir(parents=True)
  (task / "excluded_recordings.csv").touch()
  with pytest.raises(ValueError, match="直接包含"):
    recorder_details(ds, day)
  for n in ("001", "002"):
    (task / f"Pick_Drop_1214_01_{n}.csv").touch()
  assert recorder_details(ds, task) == ("20261214", ["Pick_Drop_1214_01"])
  for prefix in ("PnP", "PnD"):
    (day / f"{prefix}_261214_001.csv").touch()
  assert recorder_details(ds, day) == ("20261214", ["PnD_261214", "PnP_261214"])
  with pytest.raises(ValueError, match="须独立"):
    recorder_details(day, task)
  wrong = task.rename(day / "Pick_Drop_2026_1215_01")
  with pytest.raises(ValueError, match="日期不一致"):
    recorder_details(ds, wrong)


@pytest.fixture
def batch(tmp_path, monkeypatch):
  from scripts.process_workbench import workbench_archive as inputs
  from scripts.process_workbench import workbench_jobs as jobs

  monkeypatch.setattr(
    inputs, "local_volumes", lambda: {tmp_path: tmp_path.stat().st_dev}
  )
  monkeypatch.setattr(jobs, "local_volumes", inputs.local_volumes)
  ds = tmp_path / "dataset"
  ds.mkdir()
  recorder = tmp_path / "recorder"
  camera = tmp_path / "staging"
  recorder.mkdir()
  camera.mkdir()
  (recorder / "excluded_recordings.csv").write_text(
    "recording,recording_date,recording_no\nPnD_1213_01_001.csv,20261213,001\n"
  )
  for n in ["001", "002", "003"]:
    (recorder / f"PnD_1213_01_{n}.csv").write_text(n)
    for lens in ["00", "10"]:
      name = f"VID_20261213_120{n}_{lens}_{n}.insv"
      (camera / name).write_text(name)
  cfg = dict(
    jobs.DEFAULT,
    recorder=str(recorder),
    sources=[str(camera)],
    stem="PnD_1213_01",
    date="20261213",
  )
  jobs.save_settings(ds, cfg)
  run = jobs.location(ds) / "test-job"
  run.mkdir()
  jobs.write_json(run / "config.json", cfg)
  return jobs.Job(ds, run, -1), camera


def test_world_reference_controls_commands_and_reuse(batch):
  from scripts.process_workbench import workbench_jobs as jobs

  job, _ = batch
  legacy = dict(job.cfg, anchors="2,0,1,3")
  legacy.pop("reference_anchor_id")
  jobs.save_settings(job.ds, legacy)
  settings = ["2,0,1,3", "0.100", "audio"]
  assert jobs.reconstruction_settings(legacy) == settings
  job.state.update(
    archived=True,
    build="old",
    saved_build={"settings": settings},
    pair_ready=True,
    score="old",
    result="old",
  )
  job.save()
  jobs.save_settings(job.ds, dict(legacy, reference_anchor_id="2"))
  assert jobs.load(job.work / "state.json") == job.state

  jobs.save_settings(job.ds, dict(legacy, reference_anchor_id="3"))
  cfg = jobs.load(job.work / "config.json")
  assert cfg["anchors"] == "2,0,1,3"
  assert cfg["reference_anchor_id"] == "3"
  jobs.write_json(job.run / "config.json", cfg)
  changed = jobs.Job(job.ds, job.run, -1)
  assert changed.common[changed.common.index("--anchor-ids") + 1] == "3,2,0,1"
  assert changed.build_settings() == ["3,2,0,1", "0.100", "audio"]
  assert changed.state["archived"]
  assert not {"build", "pair_ready", "score", "result"}.intersection(changed.state)
  changed.restore_build()
  assert "build" not in changed.state


@pytest.mark.parametrize("reference", ["", "4", "1,2", "01"])
def test_invalid_world_reference_cannot_replace_settings(batch, reference):
  from scripts.process_workbench import workbench_jobs as jobs

  job, _ = batch
  with pytest.raises(ValueError, match="世界坐标系参考锚点 ID"):
    jobs.save_settings(job.ds, dict(job.cfg, reference_anchor_id=reference))
  assert jobs.load(job.work / "config.json") == job.cfg


def test_reference_selector_and_profiles(batch, monkeypatch):
  from types import SimpleNamespace

  tk = pytest.importorskip("tkinter")
  from scripts.process_workbench import specialist_workbench as ui

  try:
    root = tk.Tk()
  except tk.TclError:
    pytest.skip("Tk requires a display")
  root.withdraw()
  job, _ = batch
  monkeypatch.setattr(ui, "PREFS", job.run / "prefs.json")
  monkeypatch.setattr(ui.simpledialog, "askstring", lambda *_a, **_kw: "new")
  monkeypatch.setattr(
    ui.messagebox, "showerror", lambda _title, msg, **_kw: pytest.fail(msg)
  )
  ui.save_prefs(profiles={"legacy": ["2,1", "0.100", "audio"]})
  app = SimpleNamespace(root=root, select=lambda _ds: None)
  cfg = dict(job.cfg, x3_only=True, anchors="2,1")
  cfg.pop("reference_anchor_id")
  try:
    dialog = ui.Settings(app, job.ds, cfg)
    assert dialog.reference.get() == "2"
    assert dialog.profile.get() == "legacy"
    dialog.var["anchors"].set("0,1,2,3")
    assert tuple(map(str, dialog.reference["values"])) == ("0", "1", "2", "3")
    dialog.reference.current(3)
    assert dialog.profile.get() == ""
    dialog.save_profile()
    dialog.var["anchors"].set("0,1")
    assert dialog.reference.get() == ""
    dialog.profile.set("legacy")
    dialog.use_profile()
    assert dialog.reference.get() == "2"
    dialog.profile.set("new")
    dialog.use_profile()
    dialog.save()
    saved = ui.jobs.load(job.work / "config.json")
    assert ui.jobs.ordered_anchor_ids(saved) == "3,0,1,2"
    reopened = ui.Settings(app, job.ds, saved)
    assert reopened.reference.get() == "3"
    assert reopened.profile.get() == "new"
  finally:
    root.destroy()


def test_export_buttons_open_separate_dialogs(batch, monkeypatch):
  from unittest.mock import Mock

  tk = pytest.importorskip("tkinter")
  from scripts.process_workbench import specialist_workbench as ui
  from scripts.process_workbench import training_export_dialog as dialogs
  from scripts.process_workbench.image_config import CURRENT, LEGACY, WRIST

  try:
    root = tk.Tk()
  except tk.TclError:
    pytest.skip("Tk requires a display")
  job, _ = batch
  launch = Mock()
  monkeypatch.setattr(ui, "PREFS", job.run / "prefs.json")
  monkeypatch.setattr(ui.jobs, "launch", launch)
  monkeypatch.setattr(dialogs, "batch_rows", lambda *_: ({"001": {}, "002": {}}, {}))
  monkeypatch.setattr(dialogs, "preset_defaults", dialogs.builtin_recipe)
  try:
    app = ui.Workbench(root)
    training = app.buttons["export"]
    mother = app.buttons["export_mother"]
    assert training.instate(["disabled"]) and mother.instate(["disabled"])
    job.state.update(
      archived=True,
      build=str(job.run),
      pair_ready=True,
      pairs={"001": {"status": "pass"}},
    )
    job.save()
    app.select(job.ds)
    root.update_idletasks()
    assert training.master == mother.master
    assert training.winfo_y() == mother.winfo_y()
    assert mother.winfo_x() < training.winfo_x()
    assert mother.instate(["!disabled"]) and training.instate(["disabled"])
    for button in (mother, training):
      button.invoke()
      dialog = next(w for w in root.winfo_children() if isinstance(w, ui.ExportDialog))
      assert dialog.title() == button["text"]
      if button is mother:
        assert set(dialog.vars) == {"task", "prompt", "percent", "split"}
        assert not dialog.vicon_only.get()
        dialog.vicon_only.set(True)
      else:
        assert "preset" in dialog.vars
        assert not {"percent", "split", "task", "prompt"}.intersection(dialog.vars)
        assert dialog.vars["source"].get() == "meta_v10"
        assert LEGACY.label in dialog.summary["text"]
        dialog.add()
        dialog.vars["source"].set("meta")
        dialog.show_source()
        assert CURRENT.label in dialog.summary["text"]
        assert dialog.pending[0]["width"] == CURRENT.size
        dialog.vars["source"].set("meta_v10")
        dialog.show_source()
      dialog.start()
      assert launch.call_args.args == (job.ds, "export")
      opts = launch.call_args.kwargs["export_options"]
      assert bool(opts.get("mother")) == (button is mother)
      if button is mother:
        assert opts["recipes"] == [dialogs.mother_recipe()]
        assert opts["vicon_only"]
        for name in ("meta", "meta_v10", "meta_v2"):
          config = job.ds / "single/training" / name / "config"
          config.mkdir(parents=True)
          fmt = LEGACY if name == "meta_v10" else CURRENT
          info = dict(
            meta_format=fmt.version,
            fps=30,
            prompt="test",
            task_name="test",
            frame_format="x3_tcp_frames_v1",
            pose_frame="reconstruction_world",
            total_frames=40,
            total_episodes=1,
            features={WRIST: dict(shape=fmt.shape)},
          )
          (config / "info.json").write_text(json.dumps(info))
          for f in ("episodes.jsonl", "tasks.jsonl"):
            (config / f).write_text("{}")
        job.state.clear()
        job.save()
        app.refresh()
        assert training.instate(["!disabled"]) and mother.instate(["disabled"])
      else:
        assert opts["source"] == "meta_v10"
        assert [r["width"] for r in opts["recipes"]] == [LEGACY.size]
    monkeypatch.setattr(ui.jobs, "busy", lambda _: True)
    app.refresh()
    assert training.instate(["disabled"]) and mother.instate(["disabled"])
  finally:
    root.destroy()


def test_preflight_halts_entire_batch_and_accepts_explicit_mapping(batch):
  job, camera = batch
  for p in camera.glob("*_003.insv"):
    p.rename(p.with_name(p.name.replace("_003.insv", "_005.insv")))
  before = sorted(camera.iterdir())
  with pytest.raises(ValueError, match="整批暂停"):
    job.execute("all")
  assert sorted(camera.iterdir()) == before
  assert not (job.ds / "single/raw").exists()
  assert (job.run / "preflight.txt").read_text().count("缺少") >= 1
  mapping = job.run / "corrected.csv"
  with mapping.open("w") as f:
    w = csv.writer(f)
    w.writerow(["trial", "x3_front", "recording"])
    for n, c in [("001", "001"), ("002", "002"), ("003", "005")]:
      w.writerow([n, next(camera.glob(f"*_00_{c}.insv")).name, f"PnD_1213_01_{n}.csv"])
  job.cfg["mapping"] = str(mapping)
  assert job.execute("archive") == "归档完成"
  assert not (job.ds / "single/raw/x3/trial_261213_001").exists()
  assert (job.ds / "excluded_recordings.csv").is_file()
  assert len(list(camera.glob("*.insv"))) == 2  # excluded sources stay as captured
  assert job.execute("archive") == "归档完成"  # already cleaned retained source pairs


def test_audio_workbench_does_not_restore_onset_trimmed_state(batch):
  job, _ = batch
  assert job.cfg["boundary"] == "audio"
  job.execute("archive")
  inputs = job.camera_files()
  job.state["saved_build"] = dict(
    settings=job.build_settings(), inputs=inputs, path=str(job.run)
  )
  for folder in ("audio_state", "audio_state_end"):
    rrd = job.run / folder / "state_s8_r100/session.rrd"
    rrd.parent.mkdir(parents=True)
    rrd.touch()
    (job.run / "reconstruction.csv").write_text(
      "trial,estimate,state_rrd\n"
      + "".join(f"{n},{job.run / 'config.json'},{rrd}\n" for n in inputs)
    )
    job.restore_build()
    assert ("build" in job.state) == (folder == "audio_state_end")


def test_missing_lens_and_content_conflict_write_no_raw_files(batch):
  job, camera = batch
  extra = job.ds.parent / "extra"
  extra.mkdir()
  path = next(camera.glob("*_00_002.insv"))
  (extra / path.name).write_text("different recording")
  job.cfg["sources"].append(str(extra))
  next(camera.glob("*_10_003.insv")).unlink()
  with pytest.raises(ValueError, match="整批暂停"):
    job.execute("archive")
  assert not (job.ds / "single/raw").exists()
  report = (job.run / "preflight.txt").read_text()
  assert "同名原片内容冲突" in report and "缺少镜头" in report


def test_changed_manifest_blocks_downstream_and_requires_new_preflight(batch):
  job, _ = batch
  job.execute("archive")
  manifest = Path(job.cfg["recorder"]) / "excluded_recordings.csv"
  with manifest.open("a") as f:
    f.write("PnD_1213_01_002.csv,20261213,002\n")
  with pytest.raises(ValueError, match="采集排除清单已改变"):
    job.execute("pair")
  assert not job.state.get("archived")
  assert not job.state.get("prepared")
  assert job.execute("archive") == "归档完成"
  assert not (job.ds / "single/raw/x3/trial_261213_002").exists()
  assert (job.ds / "single/raw/x3/trial_261213_003").is_dir()


def test_retry_only_pending_even_after_partial_build(batch, monkeypatch):
  job, _ = batch
  calls = []

  def command(_program, _options, trials, _phase):
    assert _options[_options.index("--min-overlap-fraction") + 1] == "0.75"
    calls.append(trials)
    run = job.run / f"pair{len(calls)}"
    run.mkdir()
    with (run / "summary.csv").open("w") as f:
      w = csv.writer(f)
      w.writerow(["trial", "status"])
      for n in trials:
        w.writerow(
          [
            n,
            "needs_estimate"
            if n == "002" and len(calls) == 1
            else "review"
            if n == "003"
            else "pass",
          ]
        )
    pairing = Path(job.state["pairing"])
    pairing.mkdir(parents=True, exist_ok=True)
    (pairing / "latest").unlink(missing_ok=True)
    (pairing / "latest").symlink_to(run)
    return run

  monkeypatch.setattr(job, "command", command)
  monkeypatch.setattr(job, "reconstruct", lambda trials, _phase: calls.append(trials))
  job.pair(["001", "002", "003"])
  assert calls == [["001", "002", "003"], ["002"], ["002"]]
  assert job.state["pairs"]["002"]["status"] == "pass"
  assert job.state["pairs"]["003"]["status"] == "review"


def test_select_calibration_in_order_and_honor_explicit_failure(batch, monkeypatch):
  job, _ = batch
  trials = ["001", "002", "003"]
  job.state.update(
    pair_ready=True, pairs={n: {"status": "pass", "signal": "speed"} for n in trials}
  )
  build = job.run / "reconstruction.csv"
  build.write_text(
    "trial,state_status,state_rrd\n001,state_error,\n002,reused,a\n003,built,b\n"
  )
  job.state["build"] = str(job.run)
  attempted = []

  def reconstruct(_trials, _phase, cal=None):
    if cal:
      attempted.append(cal)
      candidate = "003" if cal == "auto" else cal
      status = "pass" if cal == "auto" else "scale_rejected"
      (job.run / "summary.csv").write_text(
        f"trial,stage,status\n{candidate},candidate,{status}\n"
        + "".join(f"{n},holdout,no_calibration\n" for n in trials if n != candidate)
      )
      if status == "pass":
        (job.run / "calibration.json").write_text('{"trial":"003"}')
      else:
        (job.run / "calibration.json").unlink(missing_ok=True)
    return job.run

  monkeypatch.setattr(job, "reconstruct", reconstruct)
  assert "标定 003" in job.score(trials)
  assert attempted == ["auto"]
  job.cfg["calibration"] = "002"
  with pytest.raises(ValueError, match="指定标定试次 002 失败"):
    job.score(trials)
  assert attempted == ["auto", "002"]


def test_space_check_only_budgets_missing_retained_files(batch, monkeypatch):
  import shutil
  from types import SimpleNamespace

  from scripts.process_workbench.workbench_archive import inspect

  job, camera = batch
  with monkeypatch.context() as patch:
    patch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    with pytest.raises(ValueError, match="目标盘剩余空间不足"):
      job.execute("archive")
  assert not (job.ds / "single/raw").exists()
  assert not (job.ds / "excluded_recordings.csv").exists()
  assert len(list(camera.glob("*.insv"))) == 6
  job.execute("archive")
  monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
  _, problems, _ = inspect(job.ds, job.cfg, job.run)
  assert problems == []
  assert "需新增 0 字节" in (job.run / "preflight.txt").read_text()


@pytest.mark.parametrize("failure", ["last_copy", "last_checksum", "changed_vicon"])
def test_no_staging_unlinks_until_whole_batch_verified(batch, monkeypatch, failure):
  from scripts.process_workbench import workbench_archive as archive_module

  job, camera = batch
  photos = sorted(camera.glob("*.insv"))
  real_copy = archive_module.publish_copy

  def publish(src, dst, verified):
    if failure == "last_copy" and dst.name.endswith("_003.csv"):
      raise OSError("模拟最后一条 Vicon 复制失败")
    real_copy(src, dst, verified)
    if dst.name.endswith("_003.csv") and failure == "changed_vicon":
      (dst.parent / "PnD_1213_01_261213_002.csv").write_text("changed")
    if dst.name.endswith("_003.csv") and failure == "last_checksum":
      next(camera.glob("*_10_003.insv")).write_text("changed")

  monkeypatch.setattr(archive_module, "publish_copy", publish)
  with pytest.raises((OSError, ValueError)):
    job.execute("archive")
  assert all(p.is_file() for p in photos)
  assert (job.ds / "single/raw/x3/trial_261213_002").is_dir()


def test_camera_only_archive_build_and_controls(batch, monkeypatch):
  job, camera = batch
  job.cfg.update(x3_only=True, recorder="", stem="")
  assert job.execute("check") == "预检通过，可开始归档"
  assert job.execute("archive") == "归档完成"
  assert not list(camera.glob("*.insv"))
  assert not (job.ds / "excluded_recordings.csv").exists()
  assert not (job.ds / "single/raw/vicon").exists()
  calls = []

  def command(program, options, trials, phase):
    calls.append((program, options, trials))
    with (job.run / "reconstruction.csv").open("w") as f:
      writer = csv.writer(f)
      writer.writerow(["trial", "estimate", "state_rrd"])
      writer.writerows((n, "estimate", "state") for n in trials)
    return job.run

  monkeypatch.setattr(job, "command", command)
  assert "X3 轨迹 3/3" in job.execute("reconstruct")
  assert "X3 轨迹 3/3" in job.execute("all")
  assert all(opts == ["--reconstruction-only"] for _, opts, _ in calls)
  for action in ("pair", "score"):
    with pytest.raises(ValueError, match="需要 Vicon"):
      job.execute(action)


def test_score_requires_rerun_for_historical_rotation_pair(batch):
  job, _ = batch
  job.state.update(
    pair_ready=True, pairs={"002": {"status": "pass", "signal": "rotation"}}
  )
  with pytest.raises(ValueError, match="重新运行线速度时间配对：002"):
    job.score(["002"])


def test_score_requires_independent_build(batch, monkeypatch):
  job, _ = batch
  job.state.update(
    pair_ready=True, pairs={"002": {"status": "pass", "signal": "speed"}}
  )
  monkeypatch.setattr(
    job, "reconstruct", lambda *_args: pytest.fail("unexpected reconstruction")
  )
  with pytest.raises(ValueError, match="先完成本批 X3 重建"):
    job.score(["002"])


def test_stop_session_including_grandchild_and_retry(batch, monkeypatch):
  import os
  import time

  from scripts.process_workbench import workbench_jobs as jobs

  job, _ = batch
  job.execute("archive")
  bin_dir = job.ds.parent / "bin"
  bin_dir.mkdir()
  report = bin_dir / "processes"
  shell = bin_dir / "bash"
  shell.write_text(
    f"#!{jobs.PYTHON}\n"
    "import os, signal, subprocess, sys, time\n"
    "from pathlib import Path\n"
    "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
    "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], "
    "process_group=0)\n"
    f"Path({str(report)!r}).write_text(f'{{os.getpid()}} {{child.pid}}')\n"
    "child.wait()\n"
  )
  shell.chmod(0o755)
  monkeypatch.setenv("PATH", str(bin_dir) + ":" + os.environ["PATH"])
  run = jobs.launch(job.ds, "reconstruct")
  deadline = time.monotonic() + 20
  while not report.exists() and time.monotonic() < deadline:
    time.sleep(0.05)
  ids = list(map(int, report.read_text().split()))
  # An old window must not cancel the new run.
  jobs.request_stop(job.ds, job.run)
  assert jobs.busy(job.ds) and not jobs.stopping(job.ds)
  jobs.request_stop(job.ds, run)
  jobs.request_stop(job.ds, run)
  while jobs.busy(job.ds) and time.monotonic() < deadline:
    time.sleep(0.05)
  assert not jobs.busy(job.ds)
  assert jobs.load(run / "status.json")["status"] == "stopped"
  assert jobs.load(jobs.location(job.ds) / "state.json")["archived"]
  for pid in ids:
    assert not Path(f"/proc/{pid}").exists() or jobs.process_info(pid)[0] == "Z"
  with jobs.lock(job.ds):
    pass


@pytest.mark.parametrize("accepted", ["003", None])
def test_auto_fit_prepares_holdouts_after_first_valid_lever(
  tmp_path, monkeypatch, accepted
):
  import numpy as np

  monkeypatch.syspath_prepend(
    str(Path(__file__).resolve().parents[3] / "vicon/processing")
  )
  import align_right_batch as evaluator

  trials = ["001", "002", "003", "004"]
  layers = {n: (tmp_path / n, tmp_path / n) for n in reversed(trials)}
  calls = []

  def score_trial(estimate, mocap, out, n, stage, arm, window):
    calls.append((stage, n))
    path = out / f"{n}_{stage}.npz"
    if stage == "candidate" and n != accepted:
      return path, "SE3 poses=2", "0.90"
    np.savez(path, lever_m=np.zeros(3), times=np.array([0.0, 1.0]), ate_mm=np.ones(2))
    return path, "SE3 poses=2", ""

  monkeypatch.setattr(evaluator, "score_trial", score_trial)
  args = (tmp_path, layers, {n: {} for n in trials}, [], "auto")
  if accepted:
    evaluator.evaluate_layers(
      *args, keep_going=True, windows=dict.fromkeys(trials, (0, 1))
    )
    assert [n for stage, n in calls if stage == "candidate"] == trials[:3]
    assert sorted(n for stage, n in calls if stage == "holdout") == [
      "001",
      "002",
      "004",
    ]
  else:
    with pytest.raises(SystemExit):
      evaluator.evaluate_layers(
        *args, keep_going=True, windows=dict.fromkeys(trials, (0, 1))
      )
    assert calls == [("candidate", n) for n in trials]
  with (tmp_path / "summary.csv").open() as f:
    assert sorted(row["trial"] for row in csv.DictReader(f)) == trials
  with (tmp_path / "calibration_attempts.csv").open() as f:
    assert [row["trial"] for row in csv.DictReader(f)] == [
      n for stage, n in calls if stage == "candidate"
    ]


def test_manual_rebuild_passes_only_confirmed_ids_and_invalidates_pairing(
  batch, monkeypatch
):
  job, _ = batch
  job.execute("archive")
  job.state.update(pair_ready=True, pairs={"002": {"status": "pass"}})
  (job.run / "regenerate.json").write_text('["002"]')
  calls = []

  def command(program, options, trials, phase):
    calls.append((program, options, trials))
    (job.run / "reconstruction.csv").write_text(
      "trial,estimate,state_rrd\n002,new,new-state\n003,existing,existing-state\n"
    )
    return job.run

  monkeypatch.setattr(job, "command", command)
  job.execute("reconstruct")
  assert calls == [
    (
      "reconstruct_and_calibrate.sh",
      ["--reconstruction-only", "--regenerate", "002"],
      ["002", "003"],
    )
  ]
  assert not job.state.get("pair_ready")
  assert job.state["build_rows"]["002"]["estimate"] == "new"


def test_regeneration_preserves_old_estimate_and_prefers_new_version(
  tmp_path, monkeypatch
):
  import subprocess
  from types import SimpleNamespace

  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
  import reconstruct_and_calibrate as reco

  layout = reco.DatasetLayout(tmp_path, "single")
  raw = layout.raw / "trial_261211_075"
  raw.mkdir(parents=True)
  (raw / "test_00_075.insv").touch()
  old_folder = layout.processed / raw.name

  def write_layers(folder, value):
    for rel in (
      "estimate/s.rrd",
      "viz/s.rrd",
      "blueprints/specialist.rbl",
      "assets/gripper-s.rrd",
    ):
      path = folder / rel
      path.parent.mkdir(parents=True, exist_ok=True)
      path.write_text(value)
    return folder / "estimate/s.rrd"

  old = write_layers(old_folder, "old")
  monkeypatch.setattr(
    reco, "checked_base", lambda folder, *_args, **_kw: folder / "base/s.rrd"
  )
  monkeypatch.setattr(reco, "recording", lambda *_args: None)
  monkeypatch.setattr(reco, "matches_anchors", lambda *_args: True)
  args = SimpleNamespace(
    anchor_ids="0,1,2",
    anchor_size="0.100",
    state_boundary="audio",
    regenerate=[],
    rebuild_root=layout.processed / "rebuild_123",
  )

  def run(command, _logs, env):
    assert Path(env["SPECIALIST_PROCESSED_ROOT"]) == args.rebuild_root
    write_layers(args.rebuild_root / raw.name, "new")
    return subprocess.CompletedProcess(command, 0)

  with (tmp_path / "run.log").open("w") as log:
    monkeypatch.setattr(
      reco, "run_logged", lambda *_args: pytest.fail("unexpected solver call")
    )
    assert reco.reconstruct(tmp_path, layout, "075", args, log) == ("reused", old, raw)
    monkeypatch.setattr(reco, "run_logged", run)
    args.regenerate = ["075"]
    status, new, _ = reco.reconstruct(tmp_path, layout, "075", args, log)
    assert status == "built" and new.read_text() == "new" and old.read_text() == "old"
    args.regenerate = []
    monkeypatch.setattr(
      reco, "run_logged", lambda *_args: pytest.fail("unexpected solver call")
    )
    assert reco.reconstruct(tmp_path, layout, "075", args, log) == ("reused", new, raw)


def test_vicon_results_views_and_diagnostic_scope(batch, monkeypatch):
  tk = pytest.importorskip("tkinter")
  from scripts.process_workbench import specialist_workbench as ui

  try:
    root = tk.Tk()
  except tk.TclError:
    pytest.skip("Tk requires a display")
  job, _ = batch
  monkeypatch.setattr(ui, "PREFS", job.run / "prefs.json")
  job.cfg.update(online=True, x3_only=True, batch="live_20261224_191534_435189")
  ui.jobs.write_json(job.work / "config.json", job.cfg)
  rows = [
    dict(trial=n, x3_front=n, recording="", excluded=False, frames=100)
    for n in ("001", "002", "003", "004")
  ]
  job.state.update(
    rows=rows,
    score=str(job.run),
    action="score",
    status="done",
    result={
      "001": dict(stage="candidate", status="pass", calibration_trial="001"),
      "002": dict(stage="holdout", status="pass"),
      "003": dict(stage="holdout", status="scale_rejected"),
      "004": dict(status="review"),
    },
    pairs={"004": dict(status="review", reason="待复核")},
    build_rows={"004": dict(reconstruction="reconstruction_error")},
  )
  job.save()
  (job.run / "diagnostics.csv").write_text(
    "trial,stage,status,scale,frames,rmse_mm,p50_mm,p90_mm,p99_mm\n"
    "001,candidate,pass,1,80,3,3,4,5\n"
    "002,holdout,pass,1,40,6,5,8,9\n"
    "003,holdout,scale_rejected,1.07,40,10,9,12,13\n"
  )
  ui.jobs.write_json(
    job.run / "metrics.json",
    dict(
      passed_holdouts=dict(
        trials=1, frames=40, rmse_mm=6, p50_mm=5, p90_mm=8, p99_mm=9
      ),
      all_holdouts=dict(
        trials=2, frames=80, rmse_mm=8.246, p50_mm=7, p90_mm=10, p99_mm=12
      ),
    ),
  )
  try:
    app = ui.Workbench(root)
    root.geometry("1024x650")
    app.select(job.ds)
    root.update_idletasks()
    assert app.view.get() == ui.ACCURACY
    assert app.table.xview() == (0, 1)
    assert "标定 001" in app.status["text"]
    assert app.metrics_values[1]["text"] == "6.00"
    assert app.table.set("002", "evaluated") == "40"
    assert app.table.set("003", "rmse") == "—"
    assert app.table.set("004", "status") == "重建失败"
    app.include_rejected.invoke()
    assert app.metrics_values[1]["text"] == "8.25"
    assert app.table.set("003", "rmse") == "10.00"
    app.table.selection_set("002")
    for name, key in [
      (ui.PAIRING, "corr"),
      (ui.OVERVIEW, "camera"),
      (ui.ACCURACY, "rmse"),
    ]:
      app.tabs[name].invoke()
      assert key in app.table["displaycolumns"]
      assert app.table.selection() == ("002",)
    job.state.pop("score")
    job.state.pop("result")
    job.save()
    app.select(job.ds)
    assert not app.diagnostics and not app.metrics
    assert app.view.get() == ui.OVERVIEW
    assert app.tabs[ui.ACCURACY].instate(["disabled"])
  finally:
    root.destroy()


@pytest.mark.parametrize("online", [False, True])
def test_x3_launch_keeps_archive_and_uses_confirmed_parameters(
  batch, monkeypatch, online
):
  import os
  from unittest.mock import Mock

  from scripts.process_workbench import workbench_jobs as jobs

  job, _ = batch
  cfg = dict(job.cfg)
  if online:
    cfg.update(
      online=True,
      x3_only=True,
      batch="live_20261213_130000_000001",
      pi={"trial": False},
      pi_count=2,
      sources=[],
    )
  jobs.write_json(job.work / "config.json", cfg)
  rows = [{"trial": "001"}, {"trial": "002"}]
  job.state.update(
    archived=True,
    rows=rows,
    build="old",
    pair_ready=True,
    score="old",
    saved_build={"path": "old"},
  )
  job.save()
  launch = Mock(return_value=Mock(pid=os.getpid()))
  monkeypatch.setattr(jobs.subprocess, "Popen", launch)
  options = dict(
    anchors="0,1,2,3", reference_anchor_id="1", size="0.090", boundary="hold-tap"
  )
  with pytest.raises(ValueError, match="批次设置已改变"):
    jobs.launch(
      job.ds, "reconstruct", expected_config={}, reconstruction_options=options
    )
  with pytest.raises(ValueError, match="参数"):
    jobs.launch(job.ds, "reconstruct", reconstruction_options=dict(options, sources=[]))
  assert not launch.called
  assert jobs.load(job.work / "config.json") == cfg
  assert jobs.load(job.work / "state.json") == job.state
  run = jobs.launch(
    job.ds,
    "reconstruct",
    expected_config=cfg,
    reconstruction_options=options,
    regenerate=["001"],
  )
  new = jobs.Job(job.ds, run, -1)
  assert new.cfg == jobs.load(job.work / "config.json")
  assert new.build_settings() == ["1,0,2,3", "0.090", "audio" if online else "hold-tap"]
  assert new.state["archived"] and new.state["rows"] == rows
  assert not {
    "build",
    "saved_build",
    "score",
    "pair_ready",
    "pi_requested",
  }.intersection(new.state)
  assert jobs.load(run / "regenerate.json") == ["001"]
  assert launch.call_count == 1


def test_x3_reconstruction_dialog_profiles_and_confirmation(batch, monkeypatch):
  from unittest.mock import Mock

  tk = pytest.importorskip("tkinter")
  from scripts.process_workbench import specialist_workbench as ui

  try:
    root = tk.Tk()
  except tk.TclError:
    pytest.skip("Tk requires a display")
  job, _ = batch
  monkeypatch.setattr(ui, "PREFS", job.run / "prefs.json")
  ui.save_prefs(profiles={"旧四锚点": ["0,1,2,3", "0.100", "audio"]})
  commands = []

  def scan(command, stdout, stderr):
    commands.append(command)
    json.dump(["001"] if "0,1,2,3" in command else [], stdout)
    return Mock(poll=lambda: 0, returncode=0)

  monkeypatch.setattr(ui.subprocess, "Popen", scan)
  cfg = dict(job.cfg, online=True, reference_anchor_id="1")
  trials = ["001", "002"]

  def check_now(dialog):
    dialog.after_cancel(dialog.timer)
    dialog.check_existing()

  try:
    dialog = ui.ReconstructionDialog(root, job.ds, cfg, trials)
    assert dialog.reference.get() == "1"
    assert set(dialog.table.get_children()) == {ui.BASE_PROFILE, "旧四锚点"}
    check_now(dialog)
    assert dialog.choice is None and dialog.existing == []
    assert "1,0,2" in commands[-1]
    dialog.table.selection_set("旧四锚点")
    root.update()
    assert dialog.existing is None and dialog.start.instate(["disabled"])
    assert dialog.reference.get() == "0"
    check_now(dialog)
    assert dialog.existing == ["001"] and dialog.regenerate.instate(["!disabled"])
    dialog.var["size"].set("0")
    assert dialog.timer is None and dialog.start.instate(["disabled"])
    dialog.restore()
    root.update()
    assert dialog.options() == dialog.initial and dialog.reference.get() == "1"
    dialog.destroy()
    assert dialog.choice is None and cfg["reference_anchor_id"] == "1"
    dialog = ui.ReconstructionDialog(root, job.ds, job.cfg, trials)
    dialog.table.selection_set("旧四锚点")
    root.update()
    dialog.var["boundary"].set("hold-tap")
    check_now(dialog)
    assert "hold-tap" in commands[-1]
    dialog.regenerate.invoke()
    options, regenerate = dialog.choice
    assert options["anchors"] == "0,1,2,3" and regenerate == ["001"]
    assert ui.jobs.load(job.work / "config.json") == job.cfg
  finally:
    root.destroy()

"""No real recording or device is used, even for the deletion tests."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from scripts.process_workbench import online_archive as online
from scripts.process_workbench import workbench_jobs as jobs

DAY = "20261224"
FIRST = "live_20261224_090000_000001"
SECOND = "live_20261224_110000_000002"


def make_transfer(root, name, payload=b"video"):
  common, summarize = online.validators()
  raw = root / "raw" / name
  c = raw / "001"
  day = name.split("_")[1]
  stamp = f"{day[:4]}-{day[4:6]}-{day[6:]}T09:00:00+08:00"
  common.save(
    raw / "session.json",
    dict(started_local=stamp, boot_id="test", clock="CLOCK_MONOTONIC", returncode=0),
  )
  keys = ("x3", "tactile_0013", "tactile_0014")
  streams = {
    k: dict(
      first_frame=0, last_frame=0, frames=1, hz=30 if k == "x3" else 120, dropped=0
    )
    for k in keys
  }
  sd = dict(
    ok=True,
    samples=1,
    window_samples=1,
    video_frames=1,
    hz=1000,
    remote="test.insv",
    nearest_abs_ms=dict(p95=0),
  )
  w = dict(
    start_ns=100,
    stop_ns=200,
    ok=True,
    streams=streams,
    buffered=dict(streams={k: dict(frames=1, file_bytes=len(payload)) for k in keys}),
    sd_imu=sd,
    encoder=dict(ok=True, matched=1, usable=1, actual_hz=200, p95_abs_ms=0),
    matches=dict(matched=1, worst_of_two_ms=dict(p95=0)),
    warnings=[],
  )
  common.save(raw / "windows.json", dict(ok=True, total=1, clips=[w]))
  common.save(c / "window.json", w)
  common.save(c / "x3/sd_imu.json", sd)
  for k in keys:
    (c / k).mkdir(exist_ok=True)
    (c / k / ("video.h264" if k == "x3" else "samples.mjpg")).write_bytes(payload)
    (c / k / "frames.csv").write_text(f"frame,offset,bytes\n0,0,{len(payload)}\n")
  (c / "center_matches.csv").write_text(
    "frame,exposure_center_pi_ns,valid,frame_0013,frame_0014\n0,150,1,0,0\n"
  )
  (c / "encoder_matches.csv").write_text("frame,exposure_center_pi_ns,valid\n0,150,1\n")
  (c / "encoder.csv").write_text("usable,t_mid_ns\n1,150\n")
  (c / "x3/imu_sd.csv").write_text("sd\n")
  (c / "x3/imu_aligned.csv").write_text("index,pi_ns,in_window\n0,150,1\n")
  (c / "x3/video_imu.csv").write_text("frame,exposure_center_pi_ns\n0,150\n")
  files = {
    k: dict(bytes=s[0], sha256=common.sha(raw / k)) for k, s in common.tree(raw).items()
  }
  info = dict(batch=name, started=stamp, episodes=1, x3_frames=1)
  m = dict(
    version=2, summary=info, files=files, bytes=sum(i["bytes"] for i in files.values())
  )
  summary = summarize(raw, root / "aligned" / name, info)
  token = "1" * 32
  log = root / "transfer_logs" / name / token
  common.save(log / "manifest.json", m)
  common.save(
    log / "receipt.json",
    dict(
      batch=name,
      verified=True,
      token=token,
      manifest=common.digest(m),
      files_hash=common.digest(files),
      file_count=len(files),
      bytes=m["bytes"],
      **summary,
    ),
  )
  common.save(log / "result.json", dict(batch=name, phase="VERIFIED"))
  return dict(
    jobs.DEFAULT, online=True, x3_only=True, date=day, sources=[str(root)], batch=name
  )


@pytest.fixture
def task(tmp_path, monkeypatch):
  volumes = {tmp_path: tmp_path.stat().st_dev}
  for module in (jobs, online):
    monkeypatch.setattr(module, "local_volumes", lambda: volumes)
  src = tmp_path / "data"
  ds = tmp_path / "task"
  cfg = make_transfer(src, FIRST)
  jobs.save_settings(ds, cfg)
  run = jobs.location(ds) / "run"
  run.mkdir()
  jobs.write_json(run / "config.json", cfg)
  return jobs.Job(ds, run, -1), src


def archive(job):
  job.execute("check")
  job.execute("archive")
  return job.state["cleanup_key"]


def test_append_retry_and_cleanup(task):
  job, src = task
  archive(job)
  archive(job)
  assert len(job.state["rows"]) == 1
  job.cfg = make_transfer(src, SECOND)
  jobs.save_settings(job.ds, job.cfg)
  key = archive(job)
  assert [(r["trial"], r["clip"]) for r in job.state["rows"]] == [
    ("001", "001"),
    ("002", "001"),
  ]
  assert (src / "raw" / SECOND).is_dir()
  (src / "incoming").mkdir()
  (src / "incoming" / "resume").write_bytes(b"hold")
  online.cleanup(job.ds, job.cfg, key, job.progress)
  assert (src / "raw" / FIRST).is_dir() and (src / "aligned" / FIRST).is_dir()
  assert not (src / "raw" / SECOND).exists() and not (src / "aligned" / SECOND).exists()
  assert (src / "transfer_logs" / SECOND).is_dir() and (
    src / "incoming" / "resume"
  ).exists()
  assert (job.ds / online.RAW / SECOND / "001/x3/video.h264").read_bytes() == b"video"
  assert len(online.ledger(job.ds, DAY)["rows"]) == 2


def test_recheck_all_archived_batches_without_source(task):
  job, src = task
  archive(job)
  job.cfg = make_transfer(src, SECOND)
  archive(job)
  job.execute("clean_online")
  src.rename(src.with_name("unmounted"))
  index = job.ds / online.INDEX
  before = index.read_bytes()
  job.state.clear()
  message = job.execute("check")
  assert "已核验归档" in message and "2 个批次，共 2 条" in message
  assert job.state["archived"] and not job.state["prepared"]
  assert "cleanup_key" not in job.state and "checked_key" not in job.state
  assert len(job.state["rows"]) == 2
  assert not src.exists() and index.read_bytes() == before
  assert "无需重复归档" in (job.run / "preflight.txt").read_text()
  assert FIRST in (job.run / "mapping.csv").read_text()
  # Checking the last selected batch must also catch damage in an earlier one.
  (job.ds / online.RAW / FIRST / "001/x3/video.h264").write_bytes(b"other")
  with pytest.raises(ValueError, match=FIRST + ".*SHA-256"):
    job.execute("check")
  assert not job.state["archived"] and not job.state["prepared"]


@pytest.mark.parametrize(
  "what", ["receipt", "recordings", "mapping", "hash", "missing"]
)
def test_recheck_detects_archive_damage(task, what):
  job, src = task
  archive(job)
  job.execute("clean_online")
  common, _ = online.validators()
  meta = jobs.location(job.ds) / "online_batches" / f"{FIRST}.json"
  if what == "missing":
    meta.unlink()
  elif what in ("receipt", "recordings"):
    record = online.read(meta)
    if what == "receipt":
      record["receipt"]["verified"] = False
    else:
      record["recordings"]["recordings"][0]["stop_ns"] += 1
    common.save(meta, record)
  else:
    index = online.ledger(job.ds, DAY)
    if what == "mapping":
      index["rows"][0]["frames"] += 1
    else:
      index["batches"][FIRST]["files_hash"] = "0" * 64
    common.save(job.ds / online.INDEX, index)
  with pytest.raises(ValueError, match="归档核验失败"):
    job.execute("check")
  assert "归档核验失败" in (job.run / "preflight.txt").read_text()
  assert not job.state["prepared"] and "cleanup_key" not in job.state
  assert not (src / "raw" / FIRST).exists()


@pytest.mark.parametrize("part", ["raw", "aligned"])
def test_partial_source_does_not_fall_back_to_archive(task, part):
  job, src = task
  archive(job)
  (src / part / FIRST).rename(src / part / "partial")
  with pytest.raises(FileNotFoundError):
    job.execute("check")
  assert not job.state["prepared"] and "cleanup_key" not in job.state


def test_missing_new_batch_does_not_verify_previous_archive(task):
  job, src = task
  archive(job)
  job.cfg = make_transfer(src, SECOND)
  jobs.save_settings(job.ds, job.cfg)
  src.rename(src.with_name("unmounted"))
  with pytest.raises(FileNotFoundError):
    job.execute("check")
  assert not job.state["prepared"]


def test_invalid_append_and_actions(task):
  job, src = task
  archive(job)
  saved = (job.ds / online.INDEX).read_bytes()
  with pytest.raises(ValueError, match="不同采集日"):
    jobs.save_settings(job.ds, make_transfer(src, FIRST.replace(DAY, "20261223")))
  with pytest.raises(ValueError, match="不能混合"):
    jobs.save_settings(job.ds, dict(jobs.DEFAULT, x3_only=True, date=DAY))
  with pytest.raises(ValueError, match="仅支持"):
    jobs.launch(job.ds, "all")
  with pytest.raises(ValueError, match="确认清理"):
    jobs.launch(job.ds, "clean_online")
  job.cfg = make_transfer(src, FIRST, b"other")
  with pytest.raises(ValueError, match="冲突"):
    job.execute("check")
  assert (job.ds / online.INDEX).read_bytes() == saved


@pytest.mark.parametrize("what", ["src", "dst", "link", "extra", "index", "report"])
def test_changes_block_cleanup(task, what):
  job, src = task
  key = archive(job)
  original = src / "raw" / FIRST / "001/x3/video.h264"
  dst = job.ds / online.RAW / FIRST / "001/x3/video.h264"
  if what == "link":
    original.unlink()
    original.symlink_to(dst)
  elif what == "extra":
    (src / "aligned" / FIRST / "unrelated").touch()
  elif what == "report":
    (src / "aligned" / FIRST / "recordings.json").write_text("{}")
  elif what == "index":
    (job.ds / online.INDEX).unlink()
  else:
    (original if what == "src" else dst).write_bytes(b"other")
  with pytest.raises(ValueError):
    online.cleanup(job.ds, job.cfg, key, job.progress)
  assert original.exists() and (src / "raw" / FIRST / "session.json").exists()


def test_interruption_resumes_and_low_space_stops(task, monkeypatch):
  job, src = task
  with monkeypatch.context() as m:
    m.setattr(online.shutil, "disk_usage", lambda _: SimpleNamespace(free=1))
    with pytest.raises(ValueError, match="空间不足"):
      job.execute("check")
  job.execute("check")
  with monkeypatch.context() as m:
    m.setattr(online.shutil, "copyfileobj", Mock(side_effect=OSError("interrupted")))
    with pytest.raises(OSError, match="interrupted"):
      job.execute("archive")
  assert not (job.ds / online.INDEX).exists() and (src / "raw" / FIRST).exists()
  archive(job)
  assert len(online.ledger(job.ds, DAY)["rows"]) == 1


def test_confirmation_defaults_to_keep(task, monkeypatch):
  from scripts.process_workbench import online_dialog as dialog

  job, src = task
  archive(job)
  job.state["job"] = str(job.run)
  app = SimpleNamespace(ds=job.ds, cfg=job.cfg, root=None)
  ask = Mock(side_effect=[False, True])
  launch = Mock()
  monkeypatch.setattr(dialog.messagebox, "askyesno", ask)
  monkeypatch.setattr(jobs, "launch", launch)
  dialog.confirm_cleanup(app, job.state)
  assert ask.call_args.kwargs["default"] == "no"
  launch.assert_not_called()
  dialog.confirm_cleanup(app, job.state)
  launch.assert_called_once_with(
    job.ds, "clean_online", expected_config=job.cfg, confirmed_job=str(job.run)
  )


def test_limit_and_no_input_consumption(task, monkeypatch):
  job, src = task
  existing = dict(
    date=DAY, rows=[{"trial": f"{i:03d}"} for i in range(1, 1000)], batches={}
  )
  monkeypatch.setattr(online, "ledger", lambda *_: existing)
  with pytest.raises(ValueError, match="999"):
    job.execute("check")
  assert (src / "raw" / FIRST / "001/x3/video.h264").exists()
  assert not (job.ds / online.RAW).exists()


def test_worker_cleanup_requires_current_confirmation():
  import tempfile
  import time
  from pathlib import Path

  def run(ds, action, **kwargs):
    folder = jobs.launch(ds, action, **kwargs)
    deadline = time.monotonic() + 30
    while jobs.busy(ds):
      assert time.monotonic() < deadline
      time.sleep(0.05)
    status = online.read(folder / "status.json")
    assert status["status"] == "done", (folder / "worker.log").read_text()
    return status["job"]

  # Exercise the same file-system safeguards used by the desktop worker.
  if not online.eligible(jobs.ROOT, online.local_volumes()):
    pytest.skip("Worker integration requires a supported local volume")
  with tempfile.TemporaryDirectory(dir=jobs.ROOT) as tmp:
    root = Path(tmp).resolve()
    ds, src = root / "test_task", root / "transfer"
    cfg = make_transfer(src, FIRST)
    jobs.save_settings(ds, cfg)
    run(ds, "check")
    confirmed = run(ds, "archive")
    with pytest.raises(ValueError, match="确认清理"):
      jobs.launch(ds, "clean_online", expected_config=cfg, confirmed_job="stale")
    assert (src / "raw" / FIRST).is_dir()
    run(ds, "clean_online", expected_config=cfg, confirmed_job=confirmed)
    assert not (src / "raw" / FIRST).exists()
    assert (ds / online.RAW / FIRST / "001/x3/video.h264").read_bytes() == b"video"
    assert (src / "transfer_logs" / FIRST).exists()
    with pytest.raises(ValueError, match="确认清理"):
      jobs.launch(ds, "clean_online", expected_config=cfg, confirmed_job=confirmed)
    run(ds, "check")
    state = online.read(jobs.location(ds) / "state.json")
    assert state["archived"] and not state["prepared"]
    assert "已核验归档" in state["message"]
    with pytest.raises(ValueError, match="请先检查在线输入"):
      jobs.launch(ds, "archive")
    with pytest.raises(ValueError, match="确认清理"):
      jobs.launch(ds, "clean_online", expected_config=cfg, confirmed_job=confirmed)


def test_online_source_frame_index_and_intervals():
  import numpy as np
  from scripts.process_workbench.online_mother import exposure_indices, intervals

  origin = 41750824592
  ns = origin + np.array([0, 33000170, 66000340, 100000520], dtype=np.int64)
  frames = np.array([18, 19, 20, 21])
  selected = exposure_indices(np.array([0.033000170, 0.100000520]), origin, ns)
  assert frames[selected].tolist() == [19, 21]
  with pytest.raises(ValueError, match="曝光"):
    exposure_indices(np.array([0.033000171]), origin, ns)
  assert intervals(ns, [True, False, True, True]) == [[ns[0], ns[0]], [ns[2], ns[3]]]
  assert intervals(ns, [False] * 4) == []


def test_online_missing_visual_width_keeps_pose():
  import numpy as np
  from scripts.process_workbench.online_mother import sample
  from scripts.state import online_opening
  from specialist_dataset import schema

  t = np.arange(5) * 0.033
  pair = ((t - 1e-9, np.full(5, 0.5)), (t[[0, 1, 3, 4]], np.full(4, -0.5)))
  opened = online_opening(pair, t, t)
  np.testing.assert_allclose(opened, [0.5, 0.5, np.nan, 0.5, 0.5])
  assert np.isnan(online_opening(None, t, t)).all()
  with pytest.raises(ValueError, match="曝光"):
    online_opening(((t + 0.005, np.ones(5)), pair[1]), t, t)

  class Reader:
    def entity_paths(self):
      return [schema.state_opening("right")]

    def values(self, path, component, width):
      if width == 1:
        return t[[0, 1, 3, 4]], np.full((4, 1), 0.5)
      if width == 3:
        return t, np.zeros((5, 3))
      return t, np.tile([0, 0, 0, 1], (5, 1))

  tcp = sample(Reader(), t, np.eye(4))
  assert np.isfinite(tcp[:, :9]).all()
  np.testing.assert_allclose(tcp[:, 9], opened)
  reader = Reader()
  reader.entity_paths = lambda: []
  assert np.isnan(sample(reader, t, np.eye(4))[:, 9]).all()


def test_online_reuse_ignores_appended_batches_and_detects_changed_inputs():
  from scripts.process_workbench.online_reconstruction import version_key

  cfg = SimpleNamespace(anchor_ids="0,1,2", anchor_size="0.100")
  row = dict(batch=FIRST, clip="001", trial="001", start_ns=100, stop_ns=200)
  index = dict(batches={FIRST: "digest1"})
  key = version_key(index, row, cfg)
  index["batches"][SECOND] = "digest2"
  assert key == version_key(index, row, cfg)
  assert key != version_key(index, dict(row, stop_ns=199), cfg)
  cfg.anchor_ids = "1,0,2"
  assert key != version_key(index, row, cfg)
  cfg.anchor_ids = "0,1,2"
  index["batches"][FIRST] = "other"
  assert key != version_key(index, row, cfg)


def test_online_mother_requires_own_image_format():
  from scripts.process_workbench.training_export_settings import mother_recipe, validate

  opts = dict(
    mother=True,
    online=True,
    prompt="test",
    task="test",
    split_file="",
    validation_percent=10,
    recipes=[mother_recipe(True)],
  )
  validate(opts)
  assert opts["recipes"][0]["width"] == 960
  opts["online"] = False
  with pytest.raises(ValueError, match="采集模式"):
    validate(opts)


def test_reference_change_keeps_archive_and_never_requests_transfer(tmp_path):
  ds = tmp_path / "test"
  work = jobs.location(ds)
  work.mkdir(parents=True)
  cfg = dict(
    jobs.DEFAULT,
    online=True,
    x3_only=True,
    batch=FIRST,
    date=DAY,
    sources=["/unavailable"],
  )
  jobs.write_json(work / "config.json", cfg)
  jobs.write_json(
    work / "state.json",
    dict(archived=True, build="run", build_rows={"001": {}}, rows=[{"trial": "001"}]),
  )
  with pytest.raises(ValueError, match="参考锚点"):
    jobs.set_online_reference(ds, cfg, "99")
  jobs.set_online_reference(ds, cfg, "1")
  s = jobs.load(work / "state.json")
  assert s["archived"] and s["rows"] == [{"trial": "001"}]
  assert "build" not in s and "build_rows" not in s and "pi_requested" not in s
  assert jobs.ordered_anchor_ids(jobs.load(work / "config.json")) == "1,0,2"


def test_vicon_sync_uses_original_clip_and_first_udp_arrival():
  from scripts.process_workbench.online_vicon import clock_offset

  row = dict(
    trial="018", clip="002", batch=FIRST, start_ns=1000000000, stop_ns=3000000000
  )
  session = dict(boot_id="boot", clock="CLOCK_MONOTONIC")
  manifest = dict(row, origin_pi_ns=1020000000)
  sync = dict(
    session,
    session=FIRST,
    clip=2,
    pi_start_ns=row["start_ns"],
    pi_stop_ns=row["stop_ns"],
    pc_start_ns=500000000,
    pc_minus_pi_ns=-500000000,
    first_udp_pc_ns=506000000,
    first_udp_from_start_ns=6000000,
    status="complete",
    pose_gap_over_100ms=False,
  )
  assert clock_offset(row, session, manifest, sync) == pytest.approx(0.014)
  for bad in (
    dict(boot_id="another"),
    dict(clip=18),
    dict(session=SECOND),
    dict(pi_stop_ns=3000000001),
    dict(status="incomplete"),
    dict(pose_gap_over_100ms=True),
    dict(first_udp_from_start_ns=0),
  ):
    with pytest.raises(ValueError, match="同步记录"):
      clock_offset(row, session, manifest, dict(sync, **bad))


def test_vicon_metrics_separate_scale_rejections_and_calibration(tmp_path, monkeypatch):
  import numpy as np
  from scripts.process_workbench import online_vicon as scoring

  (tmp_path / "calibration.json").write_text('{"lever_m":[0,0,0]}')
  (tmp_path / "scores").mkdir()
  results = {}
  samples = {}
  for n, stage, status, error in (
    ("001", "candidate", "pass", 100),
    ("002", "holdout", "pass", 2),
    ("003", "holdout", "scale_rejected", 8),
  ):
    results[n] = dict(stage=stage, status=status)
    samples[n] = np.full(3, error, dtype=float)
    if status == "pass":
      np.savez(
        tmp_path / "scores" / f"{n}_{stage}.npz", times=np.arange(3), ate_mm=samples[n]
      )
  monkeypatch.setattr(
    scoring, "residuals", lambda e, _window, _lever: (1.0, np.arange(3), e, e, e)
  )
  stats = scoring.diagnostics(tmp_path, results, samples, dict.fromkeys(results))
  assert stats["all_holdouts"]["p50_mm"] == 5
  assert stats["all_holdouts"]["frames"] == 6
  assert stats["passed_holdouts"]["p50_mm"] == 2
  assert stats["passed_holdouts"]["trials"] == 1


def test_sd57_matches_have_original_frame_ids_without_preroll(tmp_path):
  import json

  from scripts.process_workbench.image_config import SD57_MODE
  from scripts.process_workbench.online_base import read_clip
  from scripts.process_workbench.online_reconstruction import state_scale

  window = dict(
    mode=SD57_MODE,
    ok=True,
    start_ns=120,
    stop_ns=190,
    streams={"x3": dict(first_frame=2, last_frame=3, frames=2)},
    sd_imu=dict(calibration=dict(mode=SD57_MODE, tactile_center_add_ns=2)),
  )
  (tmp_path / "window.json").write_text(json.dumps(window))
  (tmp_path / "x3").mkdir()
  (tmp_path / "x3/frames.csv").write_text(
    "frame,exposure_center_pi_ns,duration_s\n0,60,0.01\n1,90,0.01\n2,130,0.02\n3,160,0.01\n4,200,0.01\n"
  )
  for sensor in ("0013", "0014"):
    folder = tmp_path / f"tactile_{sensor}"
    folder.mkdir()
    (folder / "frames.csv").write_text("frame,pi_ns\n0,128\n1,158\n")
  matches = tmp_path / "center_matches.csv"
  matches.write_text(
    "frame,exposure_center_pi_ns,valid,frame_0013,frame_0014,delta_ms_0013,delta_ms_0014\n"
    "2,130,1,0,0,0,0\n3,160,1,1,1,0,0\n"
  )
  _, selected, ns, _ = read_clip(tmp_path)
  assert ns.tolist() == [130, 160]
  assert selected[0]["exposure_ms"] == 20
  assert selected[1]["center_pi_ns_0014"] == 160
  (tmp_path / "online.json").write_text(json.dumps(dict(mode=SD57_MODE)))
  assert state_scale(tmp_path) == 3
  matches.write_text(matches.read_text().replace("3,160", "3,161"))
  with pytest.raises(ValueError, match="帧表"):
    read_clip(tmp_path)


def test_usb_matches_still_include_preroll(tmp_path):
  import json

  from scripts.process_workbench.online_base import read_clip
  from scripts.process_workbench.online_reconstruction import state_scale

  w = dict(
    ok=True,
    start_ns=11,
    stop_ns=35,
    streams=dict(x3=dict(first_frame=1, last_frame=2, frames=2)),
  )
  (tmp_path / "window.json").write_text(json.dumps(w))
  (tmp_path / "center_sync.json").write_text('{"parameters": {"usb": true}}')
  (tmp_path / "center_matches.csv").write_text(
    "frame,exposure_center_pi_ns,valid\n0,10,0\n1,20,1\n2,30,1\n3,40,0\n"
  )
  _, _, ns, params = read_clip(tmp_path)
  assert ns.tolist() == [20, 30] and params["usb"]
  (tmp_path / "online.json").write_text("{}")
  assert state_scale(tmp_path) == 2

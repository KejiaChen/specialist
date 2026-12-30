"""Reconstruction and mother exports may reuse checks. All media here are synthetic."""

import os
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import pytest
from scripts.process_workbench import online_archive as a
from scripts.process_workbench import online_realign as local
from scripts.process_workbench import online_reconstruction as reconstruction
from scripts.process_workbench import online_timing as timing
from scripts.process_workbench import workbench_jobs as jobs

from tests.unit.test_online_archive import DAY, FIRST, archive

pytest_plugins = ["tests.unit.test_online_archive"]


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
  monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))


@pytest.fixture
def checked(task):
  job, source = task
  archive(job)
  source.rename(source.with_name("unmounted"))
  raw = job.ds / a.RAW / FIRST
  return job, raw, a.ledger(job.ds, DAY)


def test_full_check_seeds_reconstruction_and_cleanup_stays_full(checked, monkeypatch):
  job, raw, index = checked
  common, _ = a.validators()
  sha = Mock(wraps=common.sha)
  align = Mock(wraps=a.verify_alignment)
  monkeypatch.setattr(common, "sha", sha)
  monkeypatch.setattr(a, "verify_alignment", align)
  a.inspect_archive(job.ds, index, Mock(), reuse=True)  # archive also seeds
  sha.assert_not_called()
  align.assert_not_called()
  job.execute("check")
  assert call(raw / "001/x3/video.h264") in sha.call_args_list
  assert align.call_count == 1
  sha.reset_mock()
  progress = Mock()
  a.inspect_archive(job.ds, index, progress, reuse=True)
  sha.assert_not_called()
  assert align.call_count == 1
  assert progress.call_args.args[0] == "复用已核验记录"
  a.inspect_archive(job.ds, index, progress)
  assert align.call_count == 2
  assert any(
    "试次 001" in c.args[1] and "IMU" in c.args[0] for c in progress.call_args_list
  )


def test_only_changed_file_read_and_bad_content_never_cached(checked, monkeypatch):
  job, raw, index = checked
  common, _ = a.validators()
  media = raw / "001/x3/video.h264"
  sha = Mock(wraps=common.sha)
  monkeypatch.setattr(common, "sha", sha)
  monkeypatch.setattr(a, "verify_alignment", pytest.fail)
  stat = media.stat()
  os.utime(media, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
  a.inspect_archive(job.ds, index, Mock(), reuse=True)
  a.inspect_archive(job.ds, index, Mock(), reuse=True)
  sha.assert_called_once_with(media)
  media.write_bytes(b"wrong")
  os.utime(media, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
  for _ in range(2):
    with pytest.raises(ValueError, match="SHA-256"):
      a.inspect_archive(job.ds, index, Mock(), reuse=True)


@pytest.mark.parametrize("damage", ["mapping", "record", "extra", "missing", "symlink"])
def test_cached_verification_rejects_invalid_archive(checked, damage):
  job, raw, index = checked
  media = raw / "001/x3/video.h264"
  if damage == "mapping":
    index["rows"][0]["frames"] += 1
  if damage == "record":
    meta = job.ds / "single/workbench/online_batches" / f"{FIRST}.json"
    record = a.read(meta)
    record["recordings"]["recordings"][0]["stop_ns"] += 1
    a.validators()[0].save(meta, record)
  if damage == "extra":
    (raw / "unexpected").touch()
  if damage in ("missing", "symlink"):
    media.unlink()
    if damage == "symlink":
      media.symlink_to(raw / "001/tactile_0013/samples.mjpg")
  with pytest.raises(ValueError):
    a.inspect_archive(job.ds, index, Mock(), reuse=True)


def test_broken_cache_falls_back_and_rechecks_snapshot(checked, monkeypatch):
  job, raw, index = checked
  common, _ = a.validators()
  cache = a.VerifiedFiles(raw, {}, common)
  cache.path.write_text("{")
  progress = Mock()
  a.inspect_archive(job.ds, index, progress, reuse=True)
  assert any(c.args[0] == "校验试次文件" for c in progress.call_args_list)
  cache.path.write_text("{}")
  original = a.verify_alignment

  def mutate(*args):
    result = original(*args)
    (raw / "001/x3/video.h264").write_bytes(b"wrong")
    return result

  monkeypatch.setattr(a, "verify_alignment", mutate)
  with pytest.raises(ValueError, match="复核期间"):
    a.inspect_archive(job.ds, index, progress, reuse=True)
  assert cache.path.read_text() == "{}"


def test_linked_target_and_timing_tables(tmp_path, monkeypatch):
  common, _ = a.validators()
  raw = tmp_path / FIRST
  key = "001/x3/VID_20261224_090000_00_123.insv"
  target = tmp_path / "source.insv"
  target.write_bytes(b"original")
  (raw / key).parent.mkdir(parents=True)
  (raw / key).symlink_to(os.path.relpath(target, (raw / key).parent))
  sources = {key: target}
  checksums = {key: common.sha(target)}
  cache = a.VerifiedFiles(raw, checksums, common)
  cache.save(local.snapshot(raw, sources, common))
  target.write_bytes(b"bad data")
  with pytest.raises(ValueError, match="SHA-256"):
    cache.reuse(local.snapshot(raw, sources, common), checksums, Mock())

  dest = tmp_path / "tables"
  (dest / "001/x3").mkdir(parents=True)
  for name in timing.TABLES:
    (dest / "001" / name).write_text("valid")
  result = {"clips": {"001": {"files": timing.hashes(dest / "001")}}}
  timing.verify_tables(dest, result, None)
  sha = Mock(wraps=common.sha)
  monkeypatch.setattr(common, "sha", sha)
  timing.verify_tables(dest, result, Mock())
  sha.assert_not_called()
  table = dest / "001/window.json"
  table.write_text("bad")
  with pytest.raises(ValueError, match="SHA-256"):
    timing.verify_tables(dest, result, Mock())
  sha.assert_called_once_with(table)


def test_progress_switches_back_to_reconstruction(checked, monkeypatch, capsys):
  job, _, _ = checked
  reconstruction.verification_progress("复核变动文件", "batch · 001/video", 1, 3)
  line = capsys.readouterr().out.splitlines()[-1]
  proc = MagicMock()
  proc.__enter__.return_value.stdout = [line, f"运行目录 {job.run}", "处理 001"]
  monkeypatch.setattr(jobs.subprocess, "Popen", Mock(return_value=proc))
  job.progress = Mock()
  assert job.command("fake.sh", [], ["001"], "X3 重建") == job.run
  assert job.progress.call_args_list[1:3] == [
    call("重建前 · 复核变动文件", "batch · 001/video", 1, 3),
    call("X3 重建", "001", 0, 1),
  ]


def test_batch_uses_cache_before_creating_run(checked, monkeypatch, capsys):
  job, _, _ = checked
  args = SimpleNamespace(
    list_existing=False,
    view=False,
    trials=[],
    calibration=None,
    pairing_dir=None,
    reconstruction_run=None,
    anchor_ids="0,1,2",
    anchor_size="0.1",
    reconstruction_only=True,
  )

  def stop_before_run(*args, **kwargs):
    raise RuntimeError("ready for reconstruction")

  monkeypatch.setattr(a, "verify_alignment", pytest.fail)
  monkeypatch.setattr(reconstruction.tempfile, "mkdtemp", stop_before_run)
  with pytest.raises(RuntimeError, match="ready for reconstruction"):
    reconstruction.batch(job.ds, args, None)
  assert "复用已核验记录" in capsys.readouterr().out


def test_isolated_reconstruction_does_not_publish_into_dataset(
  checked, tmp_path, monkeypatch
):
  job, _, _ = checked
  args = SimpleNamespace(
    list_existing=False,
    view=False,
    trials=["001"],
    calibration=None,
    pairing_dir=None,
    reconstruction_run=None,
    anchor_ids="0,1,2",
    anchor_size="0.1",
    reconstruction_only=True,
    regenerate=[],
    overwrite_state=False,
  )
  isolated = tmp_path / "isolated"
  original = job.ds / "single/reconstruction"
  original.mkdir(exist_ok=True)
  (original / "reconstruction.csv").write_bytes(b"original")

  def fail(clip, root, *args, **kwargs):
    assert root == isolated / "single/processed/online/001"
    raise ValueError("incomplete")

  monkeypatch.setattr(reconstruction, "solve", fail)
  assert reconstruction.batch(job.ds, args, None, output_root=isolated) == 1
  assert "incomplete" in next(isolated.rglob("001_reconstruction.log")).read_text()
  assert (original / "reconstruction.csv").read_bytes() == b"original"
  assert not (original / "latest").exists()
  with pytest.raises(FileExistsError):
    reconstruction.batch(job.ds, args, None, output_root=isolated)
  with pytest.raises(ValueError, match="独立"):
    reconstruction.batch(job.ds, args, None, output_root=job.ds / "inside")


def test_legacy_online_result_stays_reusable_without_gpu(checked, monkeypatch):
  import json

  from specialist.vi_ba import gpu_flow

  job, _, index = checked
  args = SimpleNamespace(
    list_existing=False,
    view=False,
    trials=["001"],
    calibration=None,
    pairing_dir=None,
    reconstruction_run=None,
    anchor_ids="0,1,2",
    anchor_size="0.1",
    reconstruction_only=True,
    regenerate=[],
    overwrite_state=False,
  )
  key = reconstruction.version_key(index, index["rows"][0], args)
  folder = job.ds / "single/processed/online/001" / (key + "_legacy")
  folder.mkdir(parents=True)
  data = json.dumps({"session_id": "cpu"})
  (folder / "online.json").write_text(data)
  (folder / "complete.json").write_text(
    json.dumps({"key": key, "sizes": {"online.json": len(data)}})
  )
  monkeypatch.setattr(gpu_flow, "_import_backend", pytest.fail)
  monkeypatch.setattr(reconstruction, "solve", pytest.fail)
  read_state = Mock(return_value=(folder / "state.rrd", (1, 2)))
  assert reconstruction.batch(job.ds, args, read_state) == 0
  read_state.assert_called_once()
  report = job.ds / "single/reconstruction/latest/reconstruction.csv"
  assert "reused" in report.read_text()


def test_parallel_progress_counts_completed_not_trial_positions(checked, monkeypatch):
  job, _, _ = checked
  proc = MagicMock()
  proc.__enter__.return_value.stdout = [
    f"运行目录 {job.run}",
    "重建进度 0 3 001,002",
    "重建进度 1 3 001,003",
    "重建进度 2 3 001",
    "重建进度 2 3 999",
    "重建进度 3 3 -",
  ]
  monkeypatch.setattr(jobs.subprocess, "Popen", Mock(return_value=proc))
  job.progress = Mock()
  job.command("fake.sh", [], ["001", "002", "003"], "X3 重建")
  assert job.progress.call_args_list[1:-1] == [
    call("X3 重建", "001 / 002", 0, 3),
    call("X3 重建", "001 / 003", 1, 3),
    call("X3 重建", "001", 2, 3),
    call("X3 重建", "", 3, 3),
  ]


def test_cpu_groups_balance_the_available_mask():
  assert reconstruction.cpu_groups(range(32)) == [
    [*range(8), *range(16, 24)],
    [*range(8, 16), *range(24, 32)],
  ]
  assert reconstruction.cpu_groups([5]) == [[5]]
  for count in range(2, 34):
    mask = set(range(1, count * 2, 2))
    a1, a2 = reconstruction.cpu_groups(mask)
    assert set(a1).isdisjoint(a2)
    assert set(a1).union(a2) == mask
    assert abs(len(a1) - len(a2)) <= 1


def _lane_probe(root, n):
  import time

  # The first lane waits for the second lane to pick up a third task.
  if n == "001":
    deadline = time.monotonic() + 15
    while not (root / "003").exists():
      assert time.monotonic() < deadline
      time.sleep(0.02)
  (root / n).touch()
  return n, os.getpid(), os.sched_getaffinity(0), os.environ["OMP_NUM_THREADS"]


def test_two_spawned_workers_take_next_trial_and_keep_affinity(tmp_path, monkeypatch):
  from functools import partial

  mask = os.sched_getaffinity(0)
  if len(mask) < 2:
    pytest.skip("Requires two available CPUs")
  monkeypatch.setenv("OMP_NUM_THREADS", "8")
  tasks = {n: partial(_lane_probe, tmp_path, n) for n in ("001", "002", "003")}
  progress, results = [], []
  reconstruction.build_trials(tasks, progress.append, results.append)
  assert progress[:2] == [["001", "002"], ["001", "003"]]
  assert sorted(n for n, *_ in results) == sorted(tasks)
  lanes = {n: (pid, cpus) for n, pid, cpus, threads in results if threads == "1"}
  assert lanes["002"] == lanes["003"]
  assert len({os.getpid(), lanes["001"][0], lanes["002"][0]}) == 3
  assert lanes["001"][1].isdisjoint(lanes["002"][1])
  assert lanes["001"][1] | lanes["002"][1] == mask
  assert os.sched_getaffinity(0) == mask
  assert os.environ["OMP_NUM_THREADS"] == "8"


def test_mother_reuses_archive_but_checks_reconstruction_version(checked, monkeypatch):
  from scripts.process_workbench import workbench_training as training

  job, raw, _ = checked
  row = dict(state_rrd="trial.rrd", state_boundary="online", online_key="stale")
  monkeypatch.setattr(training, "batch_rows", Mock(return_value=({"001": row}, {})))
  monkeypatch.setattr(a, "verify_alignment", pytest.fail)
  progress = Mock()
  with pytest.raises(ValueError, match="重新运行 X3 重建"):
    training.make_mother(job.run, job.ds, {}, dict(online=True), "test", progress)
  assert any(c.args[0] == "复用已核验记录" for c in progress.call_args_list)
  (raw / "001/tactile_0013/samples.mjpg").write_bytes(b"wrong")
  with pytest.raises(ValueError, match="SHA-256"):
    training.make_mother(job.run, job.ds, {}, dict(online=True), "test", progress)

"""Protocol tests with a local device double. No real SSH or camera operations."""

import io
import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from scripts.process_workbench import online_archive as online
from scripts.process_workbench import online_dialog, pi_transfer
from scripts.process_workbench import workbench_jobs as jobs

from .test_online_archive import DAY, FIRST, SECOND, archive, make_transfer


class Device:
  def __init__(self, root):
    self.root = root
    self.connection = dict(hostname="mock", pi_ip="192.0.2.5", trial=False)
    self.item = dict(batch=FIRST, phase="READY", episodes=1)
    self.requests = []
    self.receipts = []
    self.lost = False
    self.manifest = online.receipt(root, FIRST, online.tools()[0])["manifest"]

  def request(self, op, **kw):
    self.requests.append(op)
    if op == "scan":
      return dict(batches=[self.item], capture="ready", free=10**9)
    if op == "rotate":
      self.item = dict(batch=FIRST, phase="READY", episodes=1)
      return dict(batch=FIRST)
    if op == "begin":
      assert kw["batch"] == FIRST
      return dict(token=f"{len(self.requests):032x}", manifest=self.manifest)
    assert op == "finish"
    r = kw["receipt"]
    self.receipts.append(r)
    if self.lost:
      raise EOFError("模拟回执丢失")
    return dict(
      phase="CLEANED" if r["cleanup"] else "VERIFIED",
      camera=dict(confirmed=1) if r["clean_x3"] else None,
    )

  def receive(self, key, target, item):
    target.parent.mkdir(parents=True, exist_ok=True)
    data = (self.root / "raw" / FIRST / key).read_bytes()
    if target.exists() and target.read_bytes() == data:
      return 0
    target.write_bytes(data)
    return len(data)


@pytest.fixture
def direct(tmp_path, monkeypatch):
  src = tmp_path / "transfer"
  local = make_transfer(src, FIRST)
  remote = Device(src)
  transfer = online.tools()[2]
  monkeypatch.setattr(transfer, "connect", lambda *_: nullcontext(remote))
  monkeypatch.setattr(jobs, "local_volumes", lambda: {tmp_path: tmp_path.stat().st_dev})
  ds = tmp_path / "task"
  cfg = dict(local, pi=remote.connection.copy(), pi_count=1, sources=[])
  jobs.save_settings(ds, cfg)
  run = jobs.location(ds) / "run"
  run.mkdir()
  jobs.write_json(run / "config.json", cfg)
  job = jobs.Job(ds, run, -1)
  return job, remote, local


def test_scan_and_rollover_are_separate(direct):
  job, remote, _ = direct
  remote.item = dict(batch=FIRST, phase="ACTIVE", completed=1)
  scan = pi_transfer.scan()
  assert remote.requests == ["scan"]
  with pytest.raises(ValueError, match="未就绪"):
    job.execute("check")
  request = dict(connection=scan["connection"], item=dict(remote.item))
  remote.item["completed"] = 2
  with pytest.raises(ValueError, match="变化"):
    pi_transfer.scan(request)
  assert "rotate" not in remote.requests
  remote.item["completed"] = 1
  assert pi_transfer.scan(request)["batches"][0]["phase"] == "READY"
  assert remote.requests[-3:] == ["scan", "rotate", "scan"]


@pytest.mark.parametrize("interrupted", [False, True])
def test_rollover_progress_requires_final_ack(direct, monkeypatch, interrupted):
  _, remote, _ = direct
  remote.item = dict(batch=FIRST, phase="ACTIVE", completed=1)
  request = dict(connection=remote.connection, item=dict(remote.item))
  original = remote.request

  def send(op, **kw):
    reply = original(op, **kw)
    if op != "rotate":
      return reply
    assert kw["progress"] is True
    data = b"" if interrupted else json.dumps(reply).encode() + b"\n"
    remote.proc = SimpleNamespace(stdout=io.BytesIO(data))
    return dict(batch=FIRST, audited=1, total=1)

  monkeypatch.setattr(remote, "request", send)
  report = Mock()
  if interrupted:
    with pytest.raises(ValueError, match="收尾连接中断"):
      pi_transfer.scan(request, on_progress=report)
  else:
    assert (
      pi_transfer.scan(request, on_progress=report)["batches"][0]["phase"] == "READY"
    )
  report.assert_called_once_with(1, 1)
  assert remote.requests.count("rotate") == 1


def test_direct_then_local_then_append(direct):
  job, remote, local = direct
  archive(job)
  assert not remote.receipts[0]["cleanup"] and not remote.receipts[0]["clean_x3"]
  before = list(remote.requests)
  assert "已核验归档" in job.execute("check")
  assert before == remote.requests and not job.state["prepared"]
  job.cfg = local
  jobs.save_settings(job.ds, local)
  archive(job)
  assert len(job.state["rows"]) == 1
  job.cfg = make_transfer(remote.root, SECOND)
  jobs.save_settings(job.ds, job.cfg)
  archive(job)
  assert [row["trial"] for row in job.state["rows"]] == ["001", "002"]
  assert remote.requests == before


def test_missing_receipt_resume_and_ambiguous_cleanup(direct):
  job, device, _ = direct
  device.lost = True
  with pytest.raises(ValueError, match="设备回执待核对"):
    archive(job)
  assert not (job.ds / online.INDEX).exists() and not job.state.get("cleanup_key")
  device.lost = False
  expected = archive(job)
  assert device.receipts[-1]["received"] == 0
  device.lost = True
  with pytest.raises(ValueError, match="设备清理结果待核对"):
    job.execute("clean_online")
  assert device.receipts[-1]["cleanup"] and device.receipts[-1]["clean_x3"]
  assert device.receipts[-1]["token"] != expected["token"]
  with pytest.raises(ValueError, match="禁止重复"):
    pi_transfer.clean_device(job, expected)
  assert len(device.receipts) == 3
  assert "待核对" in job.execute("check")


@pytest.mark.parametrize("what", ["archive", "device", "connection", "pending"])
def test_change_blocks_cleanup(direct, what):
  job, remote, _ = direct
  archive(job)
  if what == "archive":
    (job.ds / online.RAW / FIRST / "001/x3/video.h264").write_bytes(b"other")
  elif what == "device":
    remote.manifest["created"] = "other"
  elif what == "pending":
    remote.item["last"] = "X3_PENDING"
  else:
    remote.connection["hostname"] = "another"
  with pytest.raises(ValueError):
    job.execute("clean_online")
  assert len(remote.receipts) == 1 and not remote.receipts[0]["cleanup"]


def test_confirmation_and_camera_guard(direct, monkeypatch):
  job, remote, _ = direct
  archive(job)
  job.state["job"] = str(job.run)
  app = SimpleNamespace(ds=job.ds, cfg=job.cfg, root=None)
  ask = Mock(side_effect=[False, None, True])
  launch = Mock()
  monkeypatch.setattr(online_dialog.messagebox, "askyesno", ask)
  monkeypatch.setattr(jobs, "launch", launch)
  for _ in range(2):
    online_dialog.confirm_cleanup(app, job.state)
    launch.assert_not_called()
  assert ask.call_args.kwargs["default"] == "no"
  assert FIRST in ask.call_args.args[1] and "X3 SD" in ask.call_args.args[1]
  online_dialog.confirm_cleanup(app, job.state)
  launch.assert_called_once_with(
    job.ds, "clean_online", expected_config=job.cfg, confirmed_job=str(job.run)
  )
  assert "已确认清理" in job.execute("clean_online")
  assert remote.receipts[-1]["clean_x3"] and remote.receipts[-1]["cleanup"]
  assert "已核验归档" in job.execute("check")


def test_constraints_and_low_space(direct, monkeypatch):
  job, remote, _ = direct
  with pytest.raises(ValueError, match="不同采集日"):
    jobs.save_settings(
      job.ds, dict(job.cfg, date="20261223", batch=FIRST.replace(DAY, "20261223"))
    )
  monkeypatch.setattr(
    pi_transfer.shutil, "disk_usage", lambda _: SimpleNamespace(free=0)
  )
  with pytest.raises(ValueError, match="空间不足"):
    archive(job)
  assert not remote.receipts and not (job.ds / online.INDEX).exists()


def test_picker_explains_empty_active_and_other_day(direct, monkeypatch):
  import time
  import tkinter as tk

  job, device, _ = direct
  try:
    root = tk.Tk()
  except tk.TclError:
    pytest.skip("Tk requires a display")
  other = FIRST.replace(DAY, "20261223")
  active = dict(batch=SECOND, phase="ACTIVE", completed=0)
  info = dict(
    batches=[dict(batch=other, phase="READY", episodes=2), device.item, active],
    connection=device.connection,
    capture="ready",
    free=10**9,
  )
  monkeypatch.setattr(pi_transfer, "scan", Mock(return_value=info))
  app = SimpleNamespace(root=root, ds=job.ds, cfg=job.cfg)

  def wait_for_scan(picker):
    deadline = time.monotonic() + 5
    while picker.pi_notes is None:
      root.update()
      assert time.monotonic() < deadline
      time.sleep(0.01)
    root.update()

  try:
    picker = online_dialog.LocalImport(app, job.ds.parent, append=True, direct=True)
    wait_for_scan(picker)
    assert picker.table.selection() == (FIRST,)
    assert picker.save_button.instate(["!disabled"])
    for name, reason in [(SECOND, "0 条"), (other, "20261223")]:
      picker.table.selection_set(name)
      root.update()
      assert reason in picker.note["text"]
      assert picker.save_button.instate(["disabled"])
      assert picker.rotate_button.instate(["disabled"])
    active["completed"] = 3
    picker.scan()
    wait_for_scan(picker)
    assert picker.table.selection() == (SECOND,)
    assert "已完成 3 条" in picker.note["text"]
    assert picker.rotate_button.instate(["!disabled"])
    assert picker.save_button.instate(["disabled"])
    picker.table.selection_set(FIRST)
    root.update()
    assert picker.rotate_button.instate(["disabled"])
    assert picker.save_button.instate(["!disabled"])
  finally:
    root.destroy()


def test_trial_progress_handles_interleaved_files_and_resume(direct, monkeypatch):
  job, device, _ = direct
  common, _ = online.validators()
  dst = job.ds / online.RAW / FIRST
  src = device.root / "raw" / FIRST
  files = {}
  for key in (
    "002/x3/video.h264",
    "001/x3/video.h264",
    "session.json",
    "002/tactile_0013/samples.mjpg",
    "001/tactile_0013/samples.mjpg",
  ):
    path = src / key
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(key.encode())
    files[key] = dict(bytes=path.stat().st_size, sha256=common.sha(path))
  manifest = dict(files=files, summary=dict(episodes=2))
  events = []
  job.progress = lambda *args: events.append(args)
  receive = device.receive

  def interrupt(key, target, item):
    if key == "002/tactile_0013/samples.mjpg":
      raise EOFError
    return receive(key, target, item)

  monkeypatch.setattr(device, "receive", interrupt)
  with pytest.raises(EOFError):
    pi_transfer.receive(job, device, manifest, dst, common)
  assert events[-1][2:] == (1, 2)
  assert "试次 002" in events[-1][1]
  assert all(done < 2 and total == 2 for _, _, done, total in events)

  monkeypatch.setattr(device, "receive", receive)
  events.clear()
  raw, sent = pi_transfer.receive(job, device, manifest, dst, common)
  assert sent == files["002/tactile_0013/samples.mjpg"]["bytes"]
  assert [(e[2], e[3]) for e in events] == [(0, 2), (0, 2), (1, 2), (2, 2)]
  events.clear()
  online.verify_raw(raw, files, common, job.progress, trials=2)
  assert [(e[2], e[3]) for e in events] == [(0, 2), (0, 2), (1, 2), (2, 2)]
  (raw / "002/x3/video.h264").write_bytes(b"bad")
  events.clear()
  with pytest.raises(ValueError, match="SHA-256"):
    online.verify_raw(raw, files, common, job.progress, trials=2)
  assert events[-1][2:] == (1, 2)


def test_partial_review_keeps_original_clip_numbers(direct, monkeypatch):
  job, remote, _ = direct
  remote.item = dict(batch=FIRST, phase="ACTIVE", completed=3)
  request = dict(connection=remote.connection, item=dict(remote.item))
  original = remote.request

  def respond(op, **kw):
    if op == "rotate":
      remote.item = dict(
        batch=FIRST,
        phase="PARTIAL",
        episodes=2,
        total=3,
        accepted_ids=[1, 3],
        failed={"002": "no timing anchor"},
      )
      return dict(batch=FIRST)
    return original(op, **kw)

  monkeypatch.setattr(remote, "request", respond)
  assert pi_transfer.scan(request)["batches"][0]["phase"] == "PARTIAL"
  job.cfg.update(pi_count=2, pi_accepted_ids=[1, 3])
  pi_transfer.ready(remote, job.cfg)
  with pytest.raises(ValueError, match="禁止清理"):
    pi_transfer.clean_device(job, {})
  with pytest.raises(ValueError, match="未就绪"):
    pi_transfer.ready(remote, dict(job.cfg, pi_accepted_ids=[1, 2]))
  files = {"003/x3/a": {}, "001/x3/b": {}, "session.json": {}}
  entries = list(online.trial_files(files, 2, FIRST, "接收", Mock(), ids=[1, 3]))
  assert [name for name, _ in entries] == ["session.json", "001/x3/b", "003/x3/a"]
  for ids in ([1, 2], [1, 1], [3, 1], [1, 3, 5], [True, 3]):
    with pytest.raises(ValueError):
      list(online.trial_files(files, 2, FIRST, "接收", Mock(), ids=ids))


@pytest.mark.parametrize(
  "good,bad", [(False, False), (True, False), (False, True), (True, True)]
)
def test_selective_prompts_are_independent(direct, monkeypatch, good, bad):
  job, device, _ = direct
  app = SimpleNamespace(ds=job.ds, cfg=job.cfg, root=None)
  key = dict(failed=["001", "002"], discardable=["001", "002"])
  state = dict(
    job="archive-job",
    cleanup_key=dict(
      groups={FIRST: key, SECOND: dict(failed=["001"], discardable=["001"])}
    ),
    rows=[dict(batch=FIRST), dict(batch=SECOND)],
    source_bytes=111,
  )
  ask = Mock(side_effect=[good, bad])
  launch = Mock()
  monkeypatch.setattr(online_dialog.messagebox, "askyesno", ask)
  monkeypatch.setattr(jobs, "launch", launch)
  online_dialog.confirm_cleanup(app, state)
  assert ask.call_count == 2
  assert all(c.kwargs["default"] == "no" for c in ask.call_args_list)
  assert "3 段" in ask.call_args.args[1]
  assert "#002" in ask.call_args.args[1] and SECOND in ask.call_args.args[1]
  if not good and not bad:
    launch.assert_not_called()
  else:
    assert launch.call_args.kwargs["cleanup_choices"] == dict(
      remove_accepted=good,
      discard={FIRST: ["001", "002"], SECOND: ["001"]} if bad else {},
    )


def test_group_archive_and_clean(direct, monkeypatch):
  job, device, _ = direct
  common = online.tools()[0]
  make_transfer(device.root, SECOND)
  manifests = {
    n: online.receipt(device.root, n, common)["manifest"] for n in (FIRST, SECOND)
  }
  job.cfg.update(batch=SECOND, pi_recovered=[dict(batch=FIRST, episodes=1)])
  original = device.request

  def respond(op, **kw):
    if op == "scan":
      return dict(
        capture="ready",
        batches=[
          dict(batch=n, phase="READY", episodes=1, recovered=n == FIRST)
          for n in (FIRST, SECOND)
        ],
      )
    if op == "begin":
      device.requests.append(op)
      device.name = kw["batch"]
      return dict(token=f"{len(device.requests):032x}", manifest=manifests[device.name])
    return original(op, **kw)

  def receive(key, target, item):
    target.parent.mkdir(parents=True, exist_ok=True)
    return target.write_bytes((device.root / "raw" / device.name / key).read_bytes())

  monkeypatch.setattr(device, "request", respond)
  monkeypatch.setattr(device, "receive", receive)
  key = archive(job)
  assert list(key["groups"]) == [FIRST, SECOND]
  assert [r["batch"] for r in job.state["rows"]] == [FIRST, SECOND]
  assert [r["trial"] for r in job.state["rows"]] == ["001", "002"]
  job.execute("clean_online")
  assert [r["batch"] for r in device.receipts if r["cleanup"]] == [FIRST, SECOND]

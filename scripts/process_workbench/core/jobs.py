"""Persistent worker for the local Specialist desktop. Script commands use argv, never a shell."""

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

if not __package__:
  sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.process_workbench.core import devices as capture
from scripts.process_workbench.core.paths import ROOT, SCRIPTS, WORKBENCH
from scripts.process_workbench.ingestion.offline_archive import (
  archive,
  inspect,
  raw_paths,
  safe_dir,
  trial_numbers,
)
from scripts.reconstruction_reports import (
  read_table,
  require_speed_pairs,
  uses_legacy_audio_window,
)
from scripts.utils.cleanup_archived_insv import eligible, local_volumes
from scripts.utils.json_files import write_json

WORKER = WORKBENCH / "workbench_jobs.py"
PYTHON = ROOT / ".venv/bin/python"
ACTIONS = (
  "clean_online",
  "check",
  "archive",
  "reconstruct",
  "pair",
  "score",
  "all",
  "export",
)
DEFAULT = dict(
  x3_only=False,
  recorder="",
  sources=[],
  date="",
  stem="",
  trials="",
  mapping="",
  anchors="0,1,2",
  reference_anchor_id="0",
  size="0.100",
  boundary="audio",
  calibration="",
)
INPUTS = ("recorder", "sources", "date", "stem", "trials", "mapping")
X3_FIELDS = ("anchors", "size", "boundary", "reference_anchor_id")
ANCHOR_ID = re.compile("0|[1-9][0-9]*")


def location(ds):
  return safe_dir(ds / "single/workbench")


def load(path, default=None):
  return json.loads(path.read_text()) if path.exists() else default


def reference_anchor_id(cfg):
  # Older batches encoded the world reference in the first position.
  return cfg.get("reference_anchor_id", cfg["anchors"].split(",", 1)[0])


def ordered_anchor_ids(cfg):
  """Keep the user's list intact. The reconstruction CLI takes the reference first."""
  ids = cfg["anchors"].split(",")
  if not all(ANCHOR_ID.fullmatch(s) for s in ids) or len(set(ids)) != len(ids):
    raise ValueError("锚点 ID 请填写不重复的非负整数，用英文逗号分隔")
  ref = reference_anchor_id(cfg)
  if ref not in ids:
    raise ValueError("请从锚点 ID 列表中选择世界坐标系参考锚点 ID")
  ids.remove(ref)
  return ",".join([ref, *ids])


def reconstruction_settings(cfg):
  # Preserve the format of saved_build.settings for existing batches.
  return [ordered_anchor_ids(cfg), cfg["size"], cfg["boundary"]]


def validate(cfg):
  capture.validate(cfg)
  if cfg.get("online"):
    from scripts.process_workbench.ingestion.online_archive import validate_config

    validate_config(cfg)
  if not cfg.get("x3_only"):
    if not cfg["recorder"] or not cfg["stem"] or Path(cfg["stem"]).name != cfg["stem"]:
      raise ValueError("缺少 Vicon 任务或录制前缀，请重新选择包含录制 CSV 的任务目录")
    if not Path(cfg["recorder"]).is_absolute():
      raise ValueError("recorder 来源须为绝对路径")
  datetime.strptime(cfg["date"], "%Y%m%d")
  if len(cfg["date"]) != 8:
    raise ValueError("录制日期格式为 YYYYMMDD")
  trial_numbers(cfg["trials"])
  validate_x3(cfg)
  if not re.fullmatch(r"(?:[0-9]{3})?", cfg["calibration"]):
    raise ValueError("请核对三位标定编号")


def validate_x3(cfg):
  ordered_anchor_ids(cfg)
  if (
    not re.fullmatch(r"(?:[0-9]+(?:[.][0-9]+)?|[.][0-9]+)", cfg["size"])
    or not 0 < float(cfg["size"]) < math.inf
  ):
    raise ValueError("请核对标签内方形边长（米）")
  if cfg["boundary"] not in ("audio", "hold-tap"):
    raise ValueError("请核对起止标记")


def clear_reconstruction(state):
  for key in (
    "pairing",
    "pair_ready",
    "pairs",
    "pair_runs",
    "score",
    "result",
    "build",
    "build_rows",
    "message",
    "phase",
  ):
    state.pop(key, None)


@contextmanager
def lock(ds):
  work = location(ds)
  work.mkdir(parents=True, exist_ok=True)
  with (work / "job.lock").open("a") as f:
    try:
      fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
      raise ValueError("本批任务正在运行") from exc
    if stopping(ds):
      raise ValueError("正在停止本批任务")
    yield f.fileno()


def stopping(ds):
  path = location(ds) / "stop.lock"
  if not path.exists():
    return False
  with path.open("r") as guard:
    try:
      fcntl.flock(guard, fcntl.LOCK_SH | fcntl.LOCK_NB)
      return False
    except BlockingIOError:
      return True


def busy(ds):
  if stopping(ds):
    return True
  if not (location(ds) / "job.lock").exists():
    return False
  try:
    with lock(ds):
      return False
  except ValueError:
    return True


def save_settings(ds, cfg):
  validate(cfg)
  if not eligible(ds if ds.exists() else ds.parent, local_volumes()):
    raise ValueError("任务数据集须位于本机 home 或已挂载的 2T 数据盘")
  with lock(ds):
    work = location(ds)
    old = load(work / "config.json", {})
    state = load(work / "state.json", {})
    if old and old.get("devices") != cfg.get("devices"):
      raise ValueError("不能覆盖原任务的录制设备，请新建任务")
    if old and bool(old.get("online")) != bool(cfg.get("online")):
      raise ValueError("在线与离线任务不能混合追加")
    if cfg.get("online"):
      from scripts.process_workbench.ingestion.online_archive import batch_date, ledger

      if (ds / "single/raw/x3").exists() or (ds / "single/raw/vicon").exists():
        raise ValueError("不能将离线任务改为在线任务")
      if (old and old["date"] != cfg["date"]) or (
        not cfg.get("pi")
        and batch_date(Path(cfg["sources"][0]), cfg["batch"]) != cfg["date"]
      ):
        raise ValueError("不同采集日请新建任务")
      index = ledger(ds, cfg["date"])
      state = dict(
        rows=index["rows"], archived=bool(index["rows"]) and not capture.continuous(cfg)
      )
      if cfg.get("pi"):
        state["pi_requested"] = True
    elif (ds / "single/raw/online").exists():
      raise ValueError("不能将在线任务改为离线任务")
    elif old.get("x3_only", False) != cfg.get("x3_only", False) or any(
      old.get(k) != cfg[k] for k in INPUTS
    ):
      state = {"saved_build": state["saved_build"]} if state.get("saved_build") else {}
    elif reconstruction_settings(old) != reconstruction_settings(cfg):
      clear_reconstruction(state)
    elif old.get("calibration") != cfg["calibration"]:
      for k in ("score", "result", "message", "phase"):
        state.pop(k, None)
    write_json(work / "state.json", state)
    write_json(work / "config.json", cfg)


def online_vicon_root(cfg):
  from scripts.utils.archive_exclusions import RECORDER_ROOT

  return RECORDER_ROOT / datetime.strptime(cfg["date"], "%Y%m%d").date().isoformat()


def has_online_vicon(cfg, state):
  if "devices" in cfg and "vicon" not in cfg["devices"]:
    return False
  root = online_vicon_root(cfg)
  return any(
    (root / r["batch"] / f"{r['batch']}_{r['clip']}.sync.json").is_file()
    for r in state["rows"]
    if not r["excluded"]
  )


def set_online_reference(ds, expected, ref):
  """Change the task coordinate system without preparing a new transfer."""
  with lock(ds):
    work = location(ds)
    cfg = load(work / "config.json")
    if not cfg.get("online") or cfg != expected:
      raise ValueError("在线任务设置已改变，请重新打开任务")
    if reference_anchor_id(cfg) == ref:
      return
    cfg["reference_anchor_id"] = ref
    validate(cfg)
    state = load(work / "state.json", {})
    clear_reconstruction(state)
    state.pop("saved_build", None)
    state["message"] = f"世界参考锚点已改为 {ref}，请运行 X3 重建。原有版本已保留。"
    write_json(work / "state.json", state)
    write_json(work / "config.json", cfg)


def launch(
  ds,
  action,
  *,
  regenerate=(),
  reconstruction_options=None,
  export_options=None,
  expected_config=None,
  confirmed_job=None,
  cleanup_choices=None,
):
  if action not in ACTIONS:
    raise ValueError("未知任务")
  with lock(ds) as fd:
    work = location(ds)
    cfg = load(work / "config.json")
    if cfg is None:
      raise ValueError("请先保存批次设置")
    capture.validate(cfg)
    if action == "score" and "devices" in cfg and "vicon" not in cfg["devices"]:
      raise ValueError("本批未选择 Vicon")
    if expected_config is not None and cfg != expected_config:
      raise ValueError("批次设置已改变，请重新打开任务")
    if cfg.get("online") and action not in (
      "check",
      "archive",
      "clean_online",
      "score",
      "reconstruct",
      "export",
    ):
      raise ValueError("在线任务仅支持检查、归档、重建、Vicon 比较与数据导出")
    if (
      cfg.get("online")
      and action == "archive"
      and not load(work / "state.json", {}).get("prepared")
    ):
      raise ValueError("请先检查在线输入")
    if cleanup_choices is not None and (action != "clean_online" or not cfg.get("pi")):
      raise ValueError("清理选择仅适用于本次设备归档")
    if action == "clean_online":
      previous = load(work / "state.json", {})
      if not (
        cfg.get("online")
        and confirmed_job
        and previous.get("job") == confirmed_job
        and previous.get("status") == "done"
        and previous.get("action") == "archive"
        and previous.get("cleanup_key")
      ):
        raise ValueError("没有可确认清理的在线归档，请重新核对")
    if action == "export":
      from scripts.process_workbench.training.settings import (
        validate as validate_export,
      )

      if not export_options:
        raise ValueError("缺少导出设置")
      validate_export(export_options)
    if regenerate and action != "reconstruct":
      raise ValueError("仅 X3 重建可请求重新生成轨迹")
    state = load(work / "state.json", {})
    if reconstruction_options is not None:
      if action != "reconstruct" or set(reconstruction_options) != set(X3_FIELDS):
        raise ValueError("请核对 X3 重建参数")
      updated = cfg | reconstruction_options
      if cfg.get("online"):
        updated["boundary"] = cfg["boundary"]  # Online windows come from the archive.
      validate(updated)
      if reconstruction_settings(cfg) != reconstruction_settings(updated):
        clear_reconstruction(state)
        state.pop("saved_build", None)
      cfg = updated
    run = Path(
      tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d_%H%M%S_"), dir=work)
    )
    write_json(run / "config.json", cfg)
    if cleanup_choices is not None:
      write_json(run / "cleanup_choices.json", cleanup_choices)
    if action == "export":
      write_json(run / "export_options.json", export_options)
    if regenerate:
      write_json(run / "regenerate.json", list(regenerate))
    if reconstruction_options is not None:
      write_json(work / "config.json", cfg)
    state.update(
      job=str(run),
      action=action,
      phase="启动",
      status="running",
      message="",
      current="",
      done=0,
      total=0,
    )
    write_json(work / "state.json", state)
    write_json(run / "status.json", state)
    with (run / "worker.log").open("w") as log:
      try:
        worker = subprocess.Popen(
          [PYTHON, "-u", str(WORKER), str(ds), action, str(run), str(fd)],
          start_new_session=True,
          stdin=subprocess.DEVNULL,
          stdout=log,
          stderr=subprocess.STDOUT,
          pass_fds=(fd,),
          cwd=ROOT,
        )
      except OSError as exc:
        state.update(status="failed", message=str(exc))
        write_json(work / "state.json", state)
        raise
    write_json(
      run / "worker.json", {"pid": worker.pid, "birth": process_info(worker.pid)[2]}
    )
    return run


def process_info(pid):
  # Fields after comm start with state, ppid, pgrp, session. comm may contain spaces.
  data = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()
  return data[0].decode("ascii"), int(data[3]), int(data[19])


def worker_identity(ds, run):
  saved = load(run / "worker.json", {})
  # Older workstation jobs predate worker.json. Match their complete invocation
  # and inherited batch lock before accepting them as a stop target.
  entries = [Path(f"/proc/{saved['pid']}")] if saved else Path("/proc").glob("[0-9]*")
  for entry in entries:
    pid = int(entry.name)
    try:
      args = os.fsdecode((entry / "cmdline").read_bytes()).rstrip("\0").split("\0")
      if (
        len(args) != 7
        or args[1:4] != ["-u", str(WORKER), str(ds)]
        or args[4] not in ACTIONS
        or args[5] != str(run)
        or not args[6].isdigit()
      ):
        continue
      state, session, birth = process_info(pid)
      if (
        state != "Z"
        and session == pid
        and (not saved or saved["birth"] == birth)
        and (entry / "fd" / args[6]).samefile(location(ds) / "job.lock")
      ):
        return pid, birth
    except (FileNotFoundError, ProcessLookupError, PermissionError):
      continue
  raise ValueError("本次后台进程已经结束或无法核实，请刷新任务状态")


def request_stop(ds, run):
  if not busy(ds) or load(location(ds) / "state.json", {}).get("job") != str(run):
    return
  with (location(ds) / "stop.lock").open("a") as guard:
    try:
      fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
      return
    if load(location(ds) / "state.json", {}).get("job") != str(run):
      return
    pid, birth = worker_identity(ds, run)
    with (run / "worker.log").open("a") as log:
      subprocess.Popen(
        [
          PYTHON,
          "-u",
          str(WORKER),
          "--stop",
          str(ds),
          str(run),
          str(pid),
          str(birth),
          str(guard.fileno()),
        ],
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=log,
        cwd=ROOT,
        pass_fds=(guard.fileno(),),
      )


def stop_session(ds, run, pid, birth):
  # Use pidfds so a recycled PID can never receive a signal intended for this job.
  # Scan the dedicated session, including grandchildren in a separate process group.
  start = time.monotonic()
  signalled = set()
  while True:
    try:
      if process_info(pid)[2] != birth:
        break
    except (FileNotFoundError, ProcessLookupError):
      pass
    elapsed = time.monotonic() - start
    sig = (
      signal.SIGINT
      if elapsed < 3
      else signal.SIGTERM
      if elapsed < 6
      else signal.SIGKILL
    )
    alive = False
    for entry in Path("/proc").glob("[0-9]*"):
      try:
        member = int(entry.name)
        state, session, created = process_info(member)
        if session != pid or state == "Z":
          continue
        alive = True
        if (member, created, sig) in signalled:
          continue
        fd = os.pidfd_open(member)
        try:
          if process_info(member)[1:] == (session, created):
            signal.pidfd_send_signal(fd, sig)
            signalled.add((member, created, sig))
        finally:
          os.close(fd)
      except (FileNotFoundError, ProcessLookupError, PermissionError):
        continue
    if not alive:
      break
    time.sleep(0.2)

  work = location(ds)
  # A newer run may have started after the old worker released its lock.
  with (work / "job.lock").open("r") as f:
    while True:
      try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        break
      except BlockingIOError:
        if load(work / "state.json", {}).get("job") != str(run):
          break
        time.sleep(0.1)
    current = load(work / "state.json", {})
    same = current.get("job") == str(run)
    state = current if same else load(run / "status.json", {})
    if state.get("status") != "done":
      state.update(status="stopped", message="任务已停止，可重新运行该阶段。")
      write_json(run / "status.json", state)
      if same:
        write_json(work / "state.json", state)
  print("停止请求已处理", flush=True)


def archive_stamp(ds, cfg, rows, *, only_x3=False):
  stamp = []
  for row in rows:
    if row["excluded"]:
      continue
    folder, vcdir = raw_paths(ds, cfg["date"], row["trial"])
    front = row["x3_front"]
    paths = [folder / front, folder / front.replace("_00_", "_10_")]
    if not (only_x3 or cfg.get("x3_only")):
      paths.append(vcdir / row["vicon_name"])
    for p in paths:
      s = p.stat()
      stamp.append((str(p), s.st_ino, s.st_size, s.st_mtime_ns))
  return hashlib.sha256(json.dumps(stamp).encode()).hexdigest()


class Job:
  def __init__(self, ds, run, fd):
    self.ds, self.run, self.fd = ds, run, fd
    self.work = location(ds)
    self.cfg = load(run / "config.json")
    self.state = load(self.work / "state.json", {})
    self.common = [
      "--dataset",
      str(ds),
      "--anchor-ids",
      ordered_anchor_ids(self.cfg),
      "--anchor-size",
      self.cfg["size"],
      "--state-boundary",
      self.cfg["boundary"],
    ]

  def save(self):
    write_json(self.work / "state.json", self.state)
    write_json(self.run / "status.json", self.state)

  def progress(self, phase, current, done, total):
    self.state.update(phase=phase, current=current, done=done, total=total)
    self.save()

  def mother_progress(self, phase, current, done, total):
    # Terminal states are saved unconditionally by main(), including failures/stops.
    now = time.monotonic()
    changed = self.state.get("phase") != phase
    self.state.update(phase=phase, current=current, done=done, total=total)
    if changed or done == total or now >= getattr(self, "_next_mother_save", 0):
      self.save()
      self._next_mother_save = now + 2.0

  def command(self, program, options, trials, phase):
    """Record the child-reported run path, including on partial failures."""
    cmd = [
      "bash",
      str(SCRIPTS / program),
      *self.common,
      *map(str, options),
      "--trials",
      *trials,
    ]
    self.progress(phase, "", 0, len(trials))
    print(json.dumps(cmd, ensure_ascii=False), flush=True)
    output = None
    with subprocess.Popen(
      cmd,
      cwd=ROOT,
      stdout=subprocess.PIPE,
      stderr=subprocess.STDOUT,
      text=True,
      errors="replace",
      pass_fds=(self.fd,),
      env=dict(os.environ, PYTHONUNBUFFERED="1"),
    ) as child:
      for line in child.stdout:
        print(line, end="", flush=True)
        m = re.fullmatch(r"(?:本次运行|运行目录) (/.+)", line.strip())
        if m:
          output = Path(m[1])
        m = re.fullmatch(r"重建校验 (\d+) (\d+) (\S+) (.+)", line.strip())
        if m and 0 <= int(m[1]) <= int(m[2]):
          self.progress("重建前 · " + m[3], m[4], int(m[1]), int(m[2]))
        m = re.fullmatch(r"重建进度 (\d+) (\d+) (-|\d{3}(?:,\d{3})?)", line.strip())
        if m and int(m[2]) == len(trials) and int(m[1]) <= len(trials):
          active = [] if m[3] == "-" else m[3].split(",")
          if all(n in trials for n in active):
            self.progress(phase, " / ".join(active), int(m[1]), len(trials))
        m = re.fullmatch(r"处理 ([0-9]{3})", line.strip())
        if m and m[1] in trials:
          self.progress(
            "准备评分输入" if phase == "标定与精度比较" else phase,
            m[1],
            trials.index(m[1]),
            len(trials),
          )
        m = re.fullmatch(
          r"评分进度 (标定候选|独立验证) ([0-9]{3}) (\d+) (\d+)", line.strip()
        )
        if m and m[2] in trials:
          self.progress(m[1], m[2], int(m[3]), int(m[4]))
      code = child.wait()
    if output is None or not output.is_dir():
      raise ValueError(f"{phase} 无运行结果（退出码 {code}），见本次日志")
    self.progress(phase, "", len(trials), len(trials))
    return output

  def reconstruct(self, trials, phase, cal=None, *, regenerate=()):
    options = ["--reconstruction-only"]
    if regenerate:
      options.extend(["--regenerate", *regenerate])
    if cal:
      options = [
        "--pairing-dir",
        self.state["pairing"],
        "--calibration",
        cal,
        "--reconstruction-run",
        self.state["build"],
      ]
    return self.command("reconstruct_and_calibrate.sh", options, trials, phase)

  def camera_files(self):
    return {
      r["trial"]: archive_stamp(self.ds, self.cfg, [r], only_x3=True)
      for r in self.state["rows"]
      if not r["excluded"]
    }

  def build_settings(self):
    return reconstruction_settings(self.cfg)

  def restore_build(self):
    saved = self.state.get("saved_build")
    if not saved or saved["settings"] != self.build_settings():
      return
    inputs = self.camera_files()
    if not inputs or any(
      saved["inputs"].get(n) != stamp for n, stamp in inputs.items()
    ):
      return
    table = Path(saved["path"]) / "reconstruction.csv"
    if not table.is_file():
      return
    _, rows = read_table(table)
    if all(
      n in rows
      and not uses_legacy_audio_window(rows[n])
      and all(Path(rows[n][k]).is_file() for k in ("estimate", "state_rrd"))
      for n in inputs
    ):
      self.state.update(build=saved["path"], build_rows={n: rows[n] for n in inputs})

  def build(self, trials, *, regenerate=()):
    output = self.reconstruct(trials, "X3 重建", regenerate=regenerate)
    _, rows = read_table(output / "reconstruction.csv")
    if set(rows) != set(trials):
      raise ValueError(f"重建清单未覆盖本批全部试次，见 {output}")
    self.state.update(
      build=str(output),
      build_rows=rows,
      saved_build=dict(
        path=str(output),
        inputs={n: r["online_key"] for n, r in rows.items()}
        if self.cfg.get("online")
        else self.camera_files(),
        settings=self.build_settings(),
      ),
    )
    self.save()
    count = sum(bool(row["estimate"]) for row in rows.values())
    states = sum(bool(row["state_rrd"]) for row in rows.values())
    message = f"X3 轨迹 {count}/{len(rows)} 条，state {states}/{len(rows)} 条"
    if not count:
      raise ValueError(message)
    return message

  def pair(self, trials, *, rebuild_missing=True):
    self.state.update(
      pair_ready=False,
      pairing=str(self.ds / "single/pairing" / self.run.name),
      pairs={},
      pair_runs={},
    )

    def attempt(selected):
      output = self.command(
        "pair_x3_vicon.sh",
        ["--output-dir", self.state["pairing"], "--min-overlap-fraction", "0.75"],
        selected,
        "时间配对",
      )
      _, rows = read_table(output / "summary.csv")
      if set(rows) != set(selected):
        raise ValueError("配对运行清单不完整")
      # A per-run table is filled before the publisher commits its layers and ledger.
      pairing = Path(self.state["pairing"])
      if (pairing / "latest").resolve() != output.resolve() or (
        pairing / ".publishing"
      ).is_symlink():
        raise ValueError(f"配对结果尚未完成发布，请查看本次运行日志：{output}")
      self.state["pairs"].update(rows)
      self.state["pair_runs"].update(dict.fromkeys(rows, str(output)))
      self.save()

    attempt(trials)
    pending = [
      n for n in trials if self.state["pairs"][n]["status"] == "needs_estimate"
    ]
    if pending and rebuild_missing:
      self.reconstruct(pending, "补齐轨迹")
      attempt(pending)
    self.state["pair_ready"] = True
    self.save()

  def score(self, trials):
    pairs = self.state["pairs"]
    if not self.state.get("pair_ready") or set(pairs) != set(trials):
      raise ValueError("请先完成本批时间配对")
    require_speed_pairs(pairs, trials)
    requested = self.cfg["calibration"]
    if requested and (requested not in pairs or pairs[requested]["status"] != "pass"):
      raise ValueError(f"指定标定试次 {requested} 未通过本批配对")
    if not self.state.get("build"):
      raise ValueError("请先完成本批 X3 重建")
    build = Path(self.state["build"])
    _, rows = read_table(build / "reconstruction.csv")
    if set(trials) - rows.keys():
      raise ValueError(f"重建清单未覆盖本批全部试次，见 {build}")
    excl = self.ds / "single/reconstruction/exclusions.csv"
    excluded = (
      {n for n, r in read_table(excl)[1].items() if r.get("status") == "excluded"}
      if excl.exists()
      else set()
    )
    candidates = []
    for n in trials:
      if pairs[n]["status"] != "pass":
        continue
      reason = "已排除" if n in excluded else rows[n]["state_status"]
      if n not in excluded and rows[n]["state_rrd"]:
        candidates.append(n)
      else:
        print(f"跳过标定候选 {n}：{reason}", flush=True)
    if requested and requested not in candidates:
      raise ValueError(f"指定标定试次 {requested} 被排除或缺少有效 state，见 {build}")
    if not candidates:
      raise ValueError("没有可用标定试次，本批尚无独立验证精度")
    score = self.reconstruct(trials, "标定与精度比较", requested or "auto")
    _, result = read_table(score / "summary.csv")
    if set(result) != set(trials):
      raise ValueError(f"评分清单未覆盖本批全部试次，见 {score}")
    self.state.update(score=str(score), result=result)
    self.save()
    calibration = load(score / "calibration.json", {}).get("trial")
    candidate = result.get(calibration, {})
    if (
      calibration not in candidates
      or (requested and calibration != requested)
      or candidate.get("status") != "pass"
      or candidate.get("stage") != "candidate"
    ):
      if requested:
        raise ValueError(
          f"指定标定试次 {requested} 失败：{result[requested]['status']}，见本次评分表"
        )
      raise ValueError(f"没有通过标定的试次，见 {score / 'calibration_attempts.csv'}")
    passed = sum(
      r["stage"] == "holdout" and r["status"] == "pass" for r in result.values()
    )
    message = f"标定 {calibration} · 独立验证通过 {passed} / {len(trials) - 1} 条"
    return message if passed else message + "，本批尚无独立验证精度"

  def execute(self, action):
    options = load(self.run / "export_options.json") if action == "export" else None
    if self.cfg.get("online") and (action != "export" or options.get("mother")):
      from scripts.process_workbench.ingestion.online_archive import execute, ledger

      if action not in ("reconstruct", "export", "score"):
        return execute(self, action)
      from scripts.process_workbench.reconstruction.timing import processing_index

      index = processing_index(self.ds, self.cfg, ledger(self.ds, self.cfg["date"]))
      if (
        not index["rows"]
        or not self.state.get("archived")
        or self.state.get("rows") != index["rows"]
      ):
        raise ValueError("请先完整归档并复核在线输入")
      if action in ("reconstruct", "score"):
        for key in ("score", "result", "pairs", "pair_runs"):
          self.state.pop(key, None)
      if action == "score":
        from scripts.process_workbench.vicon.evaluation import compare

        return compare(self, index)
      if action == "reconstruct":
        trials = [r["trial"] for r in index["rows"] if not r["excluded"]]
        regenerate = load(self.run / "regenerate.json", [])
        if not trials or set(regenerate) - set(trials):
          raise ValueError("请核对在线重建试次")
        self.state.pop("build", None)
        self.state.pop("build_rows", None)
        return self.build(trials, regenerate=regenerate)
    if action == "clean_online":
      raise ValueError("禁止对离线任务执行在线清理")
    s = self.state
    if action == "export":
      if options.get("mother") and (not s.get("build") or not s.get("archived")):
        raise ValueError("请先完成本批 X3 重建")
      from scripts.process_workbench.mother.builder import export

      destination, outputs = export(
        self.ds,
        s,
        options,
        self.ds / "single/training",
        self.mother_progress if options.get("mother") else self.progress,
      )
      s["training_export"] = str(destination)
      if options.get("mother"):
        return f"已导出母集：{destination}"
      return f"已导出 {len(outputs)} 组训练数据：{destination}"
    x3_only = self.cfg.get("x3_only", False)
    if x3_only and action in ("pair", "score"):
      raise ValueError("时间配对和精度比较需要 Vicon 数据")
    if action in ("check", "archive", "all"):
      for k in (
        "prepared",
        "archived",
        "rows",
        "pair_ready",
        "pairs",
        "pair_runs",
        "pairing",
        "score",
        "result",
        "build",
        "build_rows",
        "report",
      ):
        s.pop(k, None)
      self.progress("检查输入", "", 0, 0)
      s["report"] = str(self.run)
      try:
        rows, issues, marks = inspect(self.ds, self.cfg, self.run)
      except (OSError, ValueError, csv.Error) as exc:
        (self.run / "preflight.txt").write_text(str(exc), encoding="utf-8")
        raise
      s.update(rows=rows, prepared=not issues)
      if issues:
        raise ValueError(f"整批暂停 · {len(issues)} 项需核对。" + issues[0])
      if action == "check":
        copied_marks = self.ds / "excluded_recordings.csv"
        ready = all(r.get("archived") or r.get("already_removed") for r in rows)
        if (
          self.cfg["sources"]
          or not ready
          or (
            marks is not None
            and (not copied_marks.is_file() or copied_marks.read_bytes() != marks)
          )
        ):
          return "预检通过，可开始归档"
      else:
        archive(self.ds, self.cfg, rows, marks, self.progress)
      s.update(
        archived=True,
        stamp=archive_stamp(self.ds, self.cfg, rows),
        x3_stamp=archive_stamp(self.ds, self.cfg, rows, only_x3=True),
        manifest_hash=hashlib.sha256(marks).hexdigest() if marks is not None else None,
        mapping_hash=self.mapping_hash(),
      )
      self.restore_build()
      self.save()
      if action in ("archive", "check"):
        return "已核实原有归档，可开始 X3 重建" if action == "check" else "归档完成"
    else:
      for k in ("result", "score"):
        s.pop(k, None)
      if action == "reconstruct":
        for k in ("build", "build_rows", "saved_build"):
          s.pop(k, None)
      if action == "pair":
        for k in ("pair_ready", "pairs", "pair_runs", "pairing"):
          s.pop(k, None)
      try:
        camera_stamp = action == "reconstruct" and "x3_stamp" in s
        if not s.get("archived") or archive_stamp(
          self.ds, self.cfg, s["rows"], only_x3=camera_stamp
        ) != s.get("x3_stamp" if camera_stamp else "stamp"):
          raise ValueError("归档尚未完成或原片已改变，请重新检查并归档")
        archived_manifest = self.ds / "excluded_recordings.csv"
        manifests = (
          [archived_manifest]
          if (not x3_only or archived_manifest.exists() or s["manifest_hash"])
          else []
        )
        if not x3_only and action != "reconstruct":
          manifests.append(Path(self.cfg["recorder"]) / "excluded_recordings.csv")
        for manifest in manifests:
          if hashlib.sha256(manifest.read_bytes()).hexdigest() != s["manifest_hash"]:
            raise ValueError("采集排除清单已改变，请重新检查并归档")
        if action != "reconstruct" and self.mapping_hash() != s["mapping_hash"]:
          raise ValueError("人工映射已改变，请重新检查并归档")
      except (OSError, ValueError) as exc:
        for k in (
          "archived",
          "build",
          "build_rows",
          "prepared",
          "pair_ready",
          "pairs",
          "pair_runs",
          "pairing",
          "rows",
        ):
          s.pop(k, None)
        raise ValueError(f"本批需重新预检：{exc}") from exc
    trials = [r["trial"] for r in s["rows"] if not r["excluded"]]
    if not trials:
      return "本批所有试次均已排除"
    if action == "reconstruct":
      regenerate = load(self.run / "regenerate.json", [])
      if set(regenerate) - set(trials):
        raise ValueError("待重新生成的试次不在当前批次，请重新点击 X3 重建")
      if regenerate:
        # Linear-speed pairing depends on the estimated trajectory.
        for key in ("pair_ready", "pairs", "pair_runs", "pairing"):
          s.pop(key, None)
      return self.build(trials, regenerate=regenerate)
    if action == "all" and x3_only:
      return self.build(trials)
    if action == "all" and not s.get("build"):
      self.build(trials)
    if action in ("pair", "all"):
      self.pair(trials, rebuild_missing=action == "pair")
      if action == "pair":
        passed = sum(r["status"] == "pass" for r in s["pairs"].values())
        return f"配对通过 {passed} / {len(trials)} 条"
    return self.score(trials)

  def mapping_hash(self):
    path = self.cfg["mapping"]
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else ""


def main():
  if sys.argv[1:2] == ["--stop"]:
    ds_arg, run_arg, pid, birth, guard = sys.argv[2:]
    ds, run = Path(ds_arg), Path(run_arg)
    if run.parent != location(ds) or not os.path.samestat(
      os.fstat(int(guard)), (location(ds) / "stop.lock").stat()
    ):
      raise ValueError("无效的停止请求")
    stop_session(ds, run, int(pid), int(birth))
    return 0
  parser = argparse.ArgumentParser()
  parser.add_argument("dataset", type=Path)
  parser.add_argument("action", choices=ACTIONS)
  parser.add_argument("run", type=Path)
  parser.add_argument("lock_fd", type=int)
  args = parser.parse_args()
  if not os.path.samestat(
    os.fstat(args.lock_fd), (location(args.dataset) / "job.lock").stat()
  ):
    parser.error("无效批次锁")
  job = Job(args.dataset, args.run, args.lock_fd)
  try:
    message = job.execute(args.action)
    job.state.update(status="done", message=message)
  except KeyboardInterrupt:
    job.state.update(status="stopped", message="任务已停止，可重新运行该阶段。")
  except Exception as exc:
    traceback.print_exc()
    job.state.update(status="failed", message=str(exc))
  job.save()
  return int(job.state["status"] == "failed")


if __name__ == "__main__":
  sys.exit(main())

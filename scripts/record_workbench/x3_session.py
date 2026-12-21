"""Continuous X3 task events. The SQLite events table is the Vicon integration interface."""

import fcntl
import os
import sqlite3
import time
import uuid
from contextlib import closing, contextmanager
from pathlib import Path


@contextmanager
def session_lock(folder, inherited_fd=None):
  folder.mkdir(parents=True, exist_ok=True)
  path = folder / ".capture.lock"
  with (
    path.open("a") if inherited_fd is None else os.fdopen(int(inherited_fd), "a")
  ) as lock:
    if inherited_fd is not None and not os.path.samestat(
      path.stat(), os.fstat(lock.fileno())
    ):
      raise ValueError("裁剪进程的锁与采集会话不匹配")
    try:
      fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
      raise ValueError("此会话已在另一个采集或导出窗口打开") from exc
    yield lock.fileno()


def read_events(folder: Path, after_seq: int = 0) -> list[dict]:
  """Read committed events after a Vicon consumer's cursor, without taking the GUI lock."""
  uri = (folder / "capture.sqlite3").resolve().as_uri() + "?mode=ro"
  with closing(sqlite3.connect(uri, uri=True)) as db:
    db.row_factory = sqlite3.Row
    return [
      dict(row)
      for row in db.execute(
        "SELECT session.id AS session_id, events.* FROM events CROSS JOIN session "
        "WHERE seq > ? ORDER BY seq",
        (after_seq,),
      )
    ]


class Session:
  def __init__(self, folder: Path, first_trial=1):
    if not 1 <= first_trial <= 999:
      raise ValueError("首个试次号范围为 001–999")
    self.folder = folder.resolve()
    current = self.folder / "current"
    if current.exists() and not current.is_symlink():
      raise ValueError("所选目录中的 current 已被占用，请选择独立采集会话目录")
    self.db = sqlite3.connect(self.folder / "capture.sqlite3")
    self.db.row_factory = sqlite3.Row
    self.db.execute("PRAGMA journal_mode=WAL")
    self.db.executescript("""
      CREATE TABLE IF NOT EXISTS session(id TEXT PRIMARY KEY, first_trial INTEGER);
      CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY, trial INTEGER,
        kind TEXT, monotonic_ns INTEGER, utc_ns INTEGER, boot_id TEXT);
      CREATE TABLE IF NOT EXISTS trials(trial INTEGER PRIMARY KEY,
        start_ns INTEGER NOT NULL, end_ns INTEGER, excluded INTEGER DEFAULT 0);
    """)
    row = self.db.execute("SELECT * FROM session").fetchone()
    if row is None:
      with self.db:
        self.db.execute(
          "INSERT INTO session VALUES (?,?)", (uuid.uuid4().hex, first_trial)
        )
    self.id, self.first = self.db.execute("SELECT * FROM session").fetchone()
    self.boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()

  def playback_failed(self, trial):
    with self.db:
      self.db.execute(
        "INSERT INTO events(trial,kind,monotonic_ns,utc_ns,boot_id) VALUES (?,?,?,?,?)",
        (trial, "audio_error", time.monotonic_ns(), time.time_ns(), self.boot),
      )

  def rows(self):
    return [dict(r) for r in self.db.execute("SELECT * FROM trials ORDER BY trial")]

  def event(self, kind, trial=None):
    """Atomically persist the stable trial identity and both clock readings."""
    rows = self.rows()
    last = rows[-1] if rows else None
    active = last is not None and last["end_ns"] is None
    stamp, wall = time.monotonic_ns(), time.time_ns()
    if kind == "start":
      if active:
        raise ValueError("请先结束当前段")
      trial = last["trial"] + 1 if last else self.first
      if trial > 999:
        raise ValueError("本会话的三位试次号已用完")
    else:
      row = next((r for r in rows if r["trial"] == trial), None)
      if row is None:
        raise ValueError("找不到所选试次")
      if kind in ("end", "discard_end") and row["end_ns"] is not None:
        raise ValueError("该试次已结束")
      if kind in ("exclude", "restore") and (
        row["end_ns"] is None or bool(row["excluded"]) == (kind == "exclude")
      ):
        raise ValueError("该操作不适用于所选试次")
    # Fail closed: old exports cease to be current before a change is committed.
    (self.folder / "current").unlink(missing_ok=True)
    with self.db:
      if kind == "start":
        self.db.execute(
          "INSERT INTO trials(trial,start_ns) VALUES (?,?)", (trial, stamp)
        )
      elif kind in ("end", "discard_end"):
        self.db.execute(
          "UPDATE trials SET end_ns=?, excluded=? WHERE trial=?",
          (stamp, kind == "discard_end", trial),
        )
      elif kind in ("exclude", "restore"):
        self.db.execute(
          "UPDATE trials SET excluded=? WHERE trial=?", (kind == "exclude", trial)
        )
      else:
        raise ValueError(f"未知事件 {kind}")
      self.db.execute(
        "INSERT INTO events(trial,kind,monotonic_ns,utc_ns,boot_id) VALUES (?,?,?,?,?)",
        (trial, kind, stamp, wall, self.boot),
      )
    return trial

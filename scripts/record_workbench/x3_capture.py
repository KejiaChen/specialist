"""Local X3 continuous-capture console and offline trial export."""

import argparse
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
from pathlib import Path

if not __package__:
  sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.record_workbench.x3_session import Session, session_lock
from scripts.utils.desktop_fonts import CJK_FAMILIES, configure_fonts

AUDIO = Path(__file__).resolve().parents[2] / "assets/audio"
SOUNDS = {
  "start": AUDIO / "x3-start-1000hz-950ms.wav",
  "end": AUDIO / "x3-end-1600-1200hz-950ms.wav",
}


def desktop_root():
  import tkinter as tk

  root = tk.Tk()
  root.withdraw()
  family = configure_fonts(root)
  system = Path("/usr/bin/python3")
  if (
    family not in CJK_FAMILIES
    and system.is_file()
    and not Path(sys.executable).samefile(system)
  ):
    # Only switch if the desktop Tk actually sees a supported scalable font.
    probe = (
      "import tkinter as t; from tkinter import font; r=t.Tk(); r.withdraw(); "
      f"raise SystemExit(not set({CJK_FAMILIES!r}).intersection(font.families(r)))"
    )
    if subprocess.run([str(system), "-c", probe], capture_output=True).returncode == 0:
      root.destroy()
      os.execve(
        system,
        [str(system), str(Path(__file__).resolve()), *sys.argv[1:]],
        {**os.environ, "X3_CAPTURE_PROJECT_PYTHON": sys.executable},
      )
  return root


def player():
  for exe, switches in (
    ("paplay", []),
    ("aplay", ["-q"]),
    ("ffplay", ["-nodisp", "-autoexit", "-loglevel", "error"]),
  ):
    if path := shutil.which(exe):
      return [path, *switches]
  raise ValueError("需要可用的扬声器播放器：paplay、aplay 或 ffplay")


def exported(session):
  path = session.folder / "current/trials.json"
  return (
    {int(r["trial"]): r["status"] for r in json.loads(path.read_text())}
    if path.is_file()
    else {}
  )


class Console:
  def __init__(self, root, session, args):
    import tkinter as tk
    from tkinter import font, ttk

    self.root, self.session, self.args = root, session, args
    self.messages = queue.Queue()
    self.busy = False
    self.sound = None
    self.play_label = ""
    self.held = set()
    self.release_jobs = {}
    root.title("X3 连续采集")
    scale = max(1, root.winfo_fpixels("1i") / 96)
    width = min(round(840 * scale), root.winfo_screenwidth())
    height = min(round(580 * scale), root.winfo_screenheight() - 60)
    root.geometry(f"{width}x{height}")
    frame = ttk.Frame(root, padding=18)
    frame.pack(fill="both", expand=True)
    frame.columnconfigure(0, weight=1)
    frame.rowconfigure(4, weight=1)
    top = ttk.Frame(frame)
    top.grid(row=0, column=0, sticky="ew")
    body = font.nametofont("TkDefaultFont", root=root)
    self.title_font = body.copy()
    self.title_font.configure(size=round(body.cget("size") * 1.5), weight="bold")
    self.title = ttk.Label(top, font=self.title_font)
    self.title.pack(side="left")
    ttk.Label(top, text="Vicon · 未接入").pack(side="right")
    folder = ttk.Label(frame, text=f"会话目录  {session.folder}", wraplength=width - 36)
    folder.grid(row=1, column=0, sticky="ew", pady=(8, 2))
    hint = ttk.Label(
      frame,
      text="先在 X3 机身开启 360° 长录。听完开始音再操作，结束音播完再停机。",
      wraplength=width - 36,
    )
    hint.grid(row=2, column=0, sticky="ew")
    bar = ttk.Frame(frame)
    bar.grid(row=3, column=0, sticky="ew", pady=12)

    def button(parent, fn):
      b = ttk.Button(parent, command=fn)
      b.pack(side="left", padx=(0, 6))
      return b

    self.start = button(bar, lambda: self.command("start"))
    self.stop = button(bar, lambda: self.command("end"))
    self.discard = button(bar, lambda: self.command("discard_end"))
    cols = ("trial", "state", "duration", "package")
    self.table = ttk.Treeview(frame, columns=cols, show="headings", selectmode="browse")
    for key, label in zip(
      cols, ("试次", "现场标记", "按钮间隔", "裁剪结果"), strict=True
    ):
      self.table.heading(key, text=label)
      self.table.column(key, width=100, anchor="center")
    self.table.grid(row=4, column=0, sticky="nsew")
    self.table.bind("<<TreeviewSelect>>", lambda _e: self.restore_state())
    tools = ttk.Frame(frame)
    tools.grid(row=5, column=0, sticky="ew", pady=10)
    self.previous = button(tools, lambda: self.command("exclude"))
    self.restore = button(tools, lambda: self.command("restore"))
    self.restore.config(text="撤销选中段作废")
    self.cut = button(tools, self.choose_sources)
    self.cut.config(text="导入 X3 原片并裁剪…")
    self.info = tk.StringVar(value="脚踏板可模拟下方快捷键。使用时保持本窗口在前台。")
    status = ttk.Label(frame, textvariable=self.info, wraplength=width - 36)
    status.grid(row=6, column=0, sticky="ew")

    def wrap_labels(event):
      for label in (folder, hint, status):
        label.configure(wraplength=max(1, event.width - 36))

    frame.bind("<Configure>", wrap_labels)
    self.refresh()
    root.update_idletasks()
    root.minsize(
      min(width, max(680, bar.winfo_reqwidth() + 48, tools.winfo_reqwidth() + 48)),
      min(
        height,
        max(
          400,
          root.winfo_reqheight()
          - self.table.winfo_reqheight()
          + 3 * body.metrics("linespace"),
        ),
      ),
    )

    keys = {args.start_key, args.stop_key}

    def bind_widgets(widget):
      widget.bindtags(("CapturePedal", *widget.bindtags()))
      for child in widget.winfo_children():
        bind_widgets(child)

    bind_widgets(root)
    for key in keys:
      root.bind_class(
        "CapturePedal", f"<KeyPress-{key}>", lambda _e, k=key: self.press(k)
      )
      root.bind_class(
        "CapturePedal", f"<KeyRelease-{key}>", lambda _e, k=key: self.release(k)
      )
    root.bind("<FocusOut>", lambda _e: root.after_idle(self.focus_changed))
    root.protocol("WM_DELETE_WINDOW", self.close)
    root.after(100, self.poll)

  def focus_changed(self):
    if self.root.focus_displayof() is None:
      self.held.clear()

  def press(self, key):
    if job := self.release_jobs.pop(key, None):
      self.root.after_cancel(job)
    if key not in self.held:
      self.held.add(key)
      if key == self.args.start_key == self.args.stop_key:
        self.command("end" if self.active else "start")
      else:
        self.command("start" if key == self.args.start_key else "end")
    return "break"

  def release(self, key):
    def released():
      self.held.discard(key)
      self.release_jobs.pop(key, None)

    if job := self.release_jobs.pop(key, None):
      self.root.after_cancel(job)
    self.release_jobs[key] = self.root.after(45, released)
    return "break"

  def refresh(self):
    rows = self.session.rows()
    self.active = rows[-1]["trial"] if rows and rows[-1]["end_ns"] is None else None
    completed = [r for r in rows if r["end_ns"] is not None]
    self.last = completed[-1] if completed else None
    self.title.config(
      text=f"任务 {self.active:03d} 录制中" if self.active else "等待下一次任务"
    )
    live = not self.busy and self.sound is None

    def set_button(b, text, enabled):
      b.config(text=text, state="normal" if enabled else "disabled")

    set_button(self.start, f"开始任务  {self.args.start_key}", live and not self.active)
    set_button(self.stop, f"结束任务  {self.args.stop_key}", live and self.active)
    set_button(
      self.discard,
      f"作废当前段 {self.active:03d}" if self.active else "作废当前段",
      live and self.active,
    )
    set_button(
      self.previous,
      f"作废上一段 {self.last['trial']:03d}" if self.last else "作废上一段",
      live and self.last and not self.last["excluded"],
    )
    self.cut.config(state="normal" if live and rows and not self.active else "disabled")
    packages = exported(self.session)
    for row in rows:
      n = row["trial"]
      tag = "作废" if row["excluded"] else "进行中" if n == self.active else "结束"
      span = (
        "—"
        if row["end_ns"] is None
        else f"{(row['end_ns'] - row['start_ns']) / 1e9:.1f} s"
      )
      result = {"ready": "已导出", "review": "待复核", "excluded": "已排除"}.get(
        packages.get(n), "—"
      )
      values = (f"{n:03d}", tag, span, result)
      if self.table.exists(str(n)):
        self.table.item(str(n), values=values)
      else:
        self.table.insert("", "end", iid=str(n), values=values)
        self.table.see(str(n))
    self.restore_state()

  def restore_state(self):
    selected = self.table.selection()
    ok = selected and self.table.item(selected[0], "values")[1] == "作废"
    self.restore.config(
      state="normal" if ok and not self.busy and self.sound is None else "disabled"
    )

  def command(self, kind):
    if self.busy or self.sound is not None:
      return
    if (kind == "start" and self.active) or (
      kind in ("end", "discard_end") and not self.active
    ):
      return
    n = self.active
    if kind == "exclude":
      if not self.last or self.last["excluded"]:
        return
      n = self.last["trial"]
    if kind == "restore":
      selected = self.table.selection()
      if not selected:
        return
      n = int(selected[0])
    cmd = None
    try:
      tone = (
        "start"
        if kind == "start"
        else "end"
        if kind in ("end", "discard_end")
        else None
      )
      # Record the command immediately before requesting playback. Hardware and
      # scheduling delays are checked against the actual tones at import.
      cmd = [*player(), str(SOUNDS[tone])] if tone else None
      n = self.session.event(kind, n)
      if cmd:
        self.tone_trial = n
        self.sound = subprocess.Popen(
          cmd, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL
        )
        self.play_label = f"{n:03d} {'开始' if tone == 'start' else '结束'}音"
      self.info.set(
        {
          "start": "听完开始音再操作",
          "end": "已结束",
          "discard_end": "已作废并结束",
          "exclude": "已作废",
          "restore": "已撤销作废",
        }[kind]
        + f" · {n:03d}"
      )
    except OSError as exc:
      if cmd and n is not None:
        self.session.playback_failed(n)
      self.info.set(str(exc))
    except ValueError as exc:
      self.info.set(str(exc))
    self.refresh()

  def choose_sources(self):
    from tkinter import filedialog

    files = filedialog.askopenfilenames(
      parent=self.root,
      title="选择本会话的全部 _00_ 主镜头（可多选）",
      filetypes=[("X3 主镜头", "*_00_*.insv")],
    )
    if not files:
      return
    self.busy = True
    self.refresh()
    self.info.set("准备导入原片…")

    def run():
      try:
        # The worker inherits our existing session lock, including if the window
        # closes unexpectedly. Its interpreter owns the X3 media dependencies.
        python = os.environ.get("X3_CAPTURE_PROJECT_PYTHON", sys.executable)
        cmd = [
          python,
          "-u",
          str(Path(__file__).resolve()),
          "--session",
          str(self.session.folder),
          "--context",
          str(self.args.context),
          "--tolerance",
          str(self.args.tolerance),
          "--export",
          *files,
        ]
        with subprocess.Popen(
          cmd,
          stdout=subprocess.PIPE,
          stderr=subprocess.STDOUT,
          text=True,
          pass_fds=(self.args.lock_fd,),
          env={**os.environ, "X3_CAPTURE_LOCK_FD": str(self.args.lock_fd)},
        ) as child:
          last = ""
          for line in child.stdout:
            if line.strip():
              last = line.strip()
              self.messages.put(("progress", last))
          code = child.wait()
          self.messages.put(
            ("done", last if code == 0 else f"裁剪失败 ({code})：{last}")
          )
      except OSError as exc:
        self.messages.put(("done", f"裁剪失败：{exc}"))

    threading.Thread(target=run, daemon=False).start()

  def poll(self):
    if self.sound is not None and self.sound.poll() is not None:
      _, err = self.sound.communicate()
      if self.sound.returncode:
        self.session.playback_failed(self.tone_trial)
        self.info.set(
          f"{self.play_label}播放失败，试次需复核：{err.decode(errors='replace').strip()}"
        )
      self.sound = None
      self.refresh()
    while not self.messages.empty():
      kind, msg = self.messages.get_nowait()
      self.info.set(msg)
      if kind == "done":
        self.busy = False
        self.refresh()
    self.root.after(100, self.poll)

  def close(self):
    if self.busy or self.sound is not None:
      self.info.set("正在裁剪或播放标记音，请等待完成")
      return
    if self.active:
      self.info.set("请先结束或作废当前段再关闭")
      return
    self.root.destroy()


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--session", type=Path, help="独立采集会话目录，已有目录可续录")
  parser.add_argument("--first-trial", type=int, default=1, help="新会话的首个试次号")
  parser.add_argument(
    "--start-key", default="F8", help="开始键 Tk keysym；与结束键相同则单键切换"
  )
  parser.add_argument("--stop-key", default="F9", help="结束键 Tk keysym")
  parser.add_argument(
    "--context", type=float, default=2.0, help="任务两端重建留白秒数，默认 2"
  )
  parser.add_argument(
    "--tolerance", type=float, default=1.0, help="声音与按钮的匹配容差秒数"
  )
  parser.add_argument(
    "--export",
    nargs="+",
    type=Path,
    metavar="FRONT.insv",
    help="无界面，从已有会话重新裁剪",
  )
  args = parser.parse_args()
  if args.export and (
    not args.session or not (args.session / "capture.sqlite3").is_file()
  ):
    parser.error("离线裁剪需要 --session 指向已有采集会话")
  if not args.export:
    from tkinter import filedialog

    root = desktop_root()
    if args.session is None:
      path = filedialog.askdirectory(parent=root, title="新建或打开采集会话目录")
      if not path:
        return
      args.session = Path(path)
  try:
    inherited = os.environ.pop("X3_CAPTURE_LOCK_FD", None) if args.export else None
    with session_lock(args.session, inherited) as args.lock_fd:
      s = Session(args.session, args.first_trial)
      try:
        if args.export:
          from scripts.record_workbench.x3_export import export

          path, counts = export(s, args.export, args.context, args.tolerance)
          print(
            f"已导出 {counts['ready']} · 复核 {counts['review']} · 作废 {counts['excluded']}  {path}"
          )
        else:
          Console(root, s, args)
          root.deiconify()
          root.mainloop()
      finally:
        s.db.close()
  except (OSError, ValueError) as exc:
    parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
  main()

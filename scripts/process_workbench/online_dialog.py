"""Online transfer picker. SSH and file checks stay off the Tk event loop."""

import queue
import re
import shutil
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from scripts.process_workbench import online_archive as online
from scripts.process_workbench import pi_transfer as pi
from scripts.process_workbench import workbench_jobs as jobs


class LocalImport(tk.Toplevel):
  def __init__(self, app, datasets, *, append=False, direct=False):
    super().__init__(app.root)
    self.app = app
    self.datasets = datasets
    self.ds = app.ds if append else None
    self.cfg = app.cfg.copy() if append else dict(jobs.DEFAULT)
    self.title("追加在线批次" if append else "新建在线任务")
    self.transient(app.root)
    self.grab_set()
    form = ttk.Frame(self, padding=18)
    form.pack(fill="both", expand=True)
    form.columnconfigure(1, weight=1)
    self.name = tk.StringVar(self, self.ds.name if append else "")
    self.direct = tk.BooleanVar(self, direct)
    self.source = tk.StringVar(
      self, (self.cfg["sources"] or [str(online.DEFAULT_SOURCE)])[0]
    )
    self.scan_id = 0
    source_bar = ttk.Frame(form)
    source_bar.grid(row=1, column=0, columnspan=3, sticky="w", pady=6)
    for label, value in [("本地回传目录", False), ("树莓派有线直传", True)]:
      ttk.Radiobutton(
        source_bar, text=label, value=value, variable=self.direct, command=self.scan
      ).pack(side="left", padx=(0, 18))
    ttk.Label(form, text="任务名称").grid(row=0, column=0, sticky="w", padx=(0, 12))
    ttk.Entry(
      form, textvariable=self.name, state="readonly" if append else "normal"
    ).grid(row=0, column=1, sticky="ew", pady=5)
    self.local = ttk.Frame(form)
    self.local.grid(row=2, column=0, columnspan=3, sticky="ew")
    self.local.columnconfigure(0, weight=1)
    ttk.Entry(self.local, textvariable=self.source, width=52, state="readonly").grid(
      row=0, column=0, sticky="ew"
    )
    ttk.Button(self.local, text="选择…", command=self.browse).grid(
      row=0, column=1, padx=(8, 0)
    )
    self.network = ttk.Frame(form)
    self.network.grid(row=2, column=0, columnspan=3, sticky="ew")
    self.refresh_button = ttk.Button(self.network, text="重新扫描", command=self.scan)
    self.refresh_button.pack(side="left")
    self.rotate_button = ttk.Button(
      self.network, text="收尾待机批次…", command=self.rotate
    )
    self.rotate_button.pack(side="left", padx=8)
    self.endpoint = ttk.Label(self.network)
    self.endpoint.pack(side="right")
    self.table = ttk.Treeview(
      form,
      columns=("date", "batch", "count", "status"),
      show="headings",
      height=7,
      selectmode="browse",
    )
    for key, label, width in [
      ("date", "采集日期", 110),
      ("batch", "原始批次", 310),
      ("count", "试次数", 80),
      ("status", "状态", 142),
    ]:
      self.table.heading(key, text=label)
      self.table.column(key, width=width, anchor="w")
    self.table.bind("<<TreeviewSelect>>", self.update_selection)
    self.table.grid(row=3, column=0, columnspan=3, sticky="nsew")
    scroll = ttk.Scrollbar(form, orient="vertical", command=self.table.yview)
    scroll.grid(row=3, column=3, sticky="ns")
    self.table.configure(yscrollcommand=scroll.set)
    self.note = ttk.Label(form, wraplength=530, justify="left")
    self.note.grid(row=4, column=0, columnspan=3, sticky="w", pady=12)
    self.save_button = ttk.Button(form, text="保存并检查输入", command=self.save)
    self.save_button.grid(row=5, column=1, sticky="e")
    ttk.Button(form, text="取消", command=self.destroy).grid(
      row=5, column=2, padx=(8, 0)
    )
    self.scan()

  def browse(self):
    chosen = filedialog.askdirectory(
      parent=self, initialdir=self.source.get(), mustexist=True
    )
    if chosen:
      self.source.set(str(Path(chosen).resolve()))
      self.scan()

  def scan(self, rotate=None):
    self.scan_id += 1
    self.pi_notes = None
    self.active = None
    self.table.delete(*self.table.get_children())
    self.remote = {}
    if self.direct.get():
      self.local.grid_remove()
      self.network.grid()
      self.scan_pi(rotate)
      return
    self.network.grid_remove()
    self.local.grid()
    root = Path(self.source.get())
    day = self.cfg["date"]
    try:
      for path in sorted((root / "raw").glob("live_*"), reverse=True):
        if not online.BATCH.fullmatch(path.name):
          continue
        try:
          date = online.batch_date(root, path.name)
          count = len(
            online.read(root / "aligned" / path.name / "recordings.json")["recordings"]
          )
        except (KeyError, TypeError, ValueError, OSError):
          date, count = "需检查", "—"
        self.table.insert(
          "", "end", iid=path.name, values=(date, path.name, count, "本地回传")
        )
    except OSError as e:
      self.note.configure(text=str(e))
      self.save_button.configure(state="disabled")
      return
    found = self.table.get_children()
    if found:
      self.table.selection_set(found[0])
    self.save_button.configure(state="normal" if found else "disabled")
    self.note.configure(
      text=(f"仅可追加 {day} 采集的批次。 " if day else "")
      + (
        "检查通过后点击「数据归档」。源文件仅在整批校验成功并确认后清理。"
        if found
        else "没有正式回传批次。请选择包含 raw、aligned 和 transfer_logs 的数据目录。"
      )
    )

  def scan_pi(self, rotate):
    self.save_button.configure(state="disabled")
    self.refresh_button.configure(state="disabled")
    self.rotate_button.configure(state="disabled")
    self.endpoint.configure(text="")
    self.note.configure(
      text="正在收尾并核对批次…"
      if rotate
      else "正在扫描有线连接，扫描不会收尾或清理设备。"
    )
    result = queue.Queue()
    generation = self.scan_id

    def worker():
      try:
        result.put(pi.scan(rotate))
      except Exception as exc:
        result.put(str(exc))

    def poll():
      if generation != self.scan_id:
        return
      try:
        info = result.get_nowait()
      except queue.Empty:
        self.after(150, poll)
        return
      self.refresh_button.configure(state="normal")
      if isinstance(info, str):
        self.note.configure(text=info)
        return
      self.connection = info["connection"]
      try:
        free = shutil.disk_usage(self.ds or self.datasets).free
      except OSError as exc:
        self.note.configure(text=f"无法读取归档盘，请检查挂载情况 · {exc}")
        return
      self.endpoint.configure(
        text=f"{self.connection['pi_ip']} · 设备 {info['free'] / 2**30:.1f} GiB 可用 · 归档盘 {free / 2**30:.1f} GiB 可用"
      )
      self.pi_notes = {}
      for b in reversed(info["batches"]):
        name, phase = b["batch"], b["phase"]
        if (
          not online.BATCH.fullmatch(name)
          or phase == "EMPTY"
          or self.table.exists(name)
        ):
          continue
        day = name.split("_")[1]
        count = b.get("episodes", b.get("completed", "—"))
        label, note = "未就绪", "该批次尚未就绪，请重新扫描。"
        if phase == "ACTIVE":
          if info["capture"] != "ready":
            label, note = (
              "采集中 / 处理中",
              "请等采集停止并进入待机后，再点击「重新扫描」。",
            )
          elif not b.get("completed"):
            label = "待机 · 空批次"
            note = "这是待机空批次，已完成 0 条，无法收尾或直传。请选有记录的就绪批次，或采集后重新扫描。"
          else:
            self.active = b
            label = "待机 · 可收尾"
            note = f"已完成 {count} 条。请先点「收尾待机批次…」，收尾后才能直传。"
        elif phase == "CLEANUP_PENDING" or b.get("last") in (
          "X3_PENDING",
          "CLEANUP_PENDING",
          "CLEANED",
        ):
          label, note = "清理待核对", "请先核对设备与本机的清理回执，不要重复清理。"
        elif phase == "INCOMPLETE":
          label, note = (
            "未完成",
            "批次缺少完整采集记录，无法直传。请检查设备上的采集状态。",
          )
        elif phase == "SKIPPED":
          label, note = "验收未通过", b.get("reason") or "请检查设备上的采集报告。"
        elif phase == "READY":
          if self.ds and day != self.cfg["date"]:
            label = "非同日"
            note = f"该批次采集于 {day}，当前任务只允许追加 {self.cfg['date']} 的记录。请新建任务或打开同日任务。"
          else:
            self.remote[name] = b
            label = "已回传 · 可复核" if b.get("last") == "VERIFIED" else "就绪"
            note = f"{label}，共 {count} 条。保存并检查输入后，点击「数据归档」开始或继续直传。默认保留设备原件。"
        self.pi_notes[name] = note
        self.table.insert("", "end", iid=name, values=(day, name, count, label))
      if self.active:
        self.table.selection_set(self.active["batch"])
      elif self.remote:
        self.table.selection_set(next(iter(self.remote)))
      elif self.pi_notes:
        self.table.selection_set(next(iter(self.pi_notes)))
      self.update_selection()

    threading.Thread(target=worker, daemon=True).start()
    self.after(100, poll)

  def update_selection(self, _event=None):
    if not self.direct.get() or self.pi_notes is None:
      return
    selection = self.table.selection()
    name = selection[0] if selection else None
    self.save_button.configure(state="normal" if name in self.remote else "disabled")
    can_rotate = self.active and self.active["batch"] == name
    self.rotate_button.configure(state="normal" if can_rotate else "disabled")
    note = self.pi_notes.get(
      name, "请选择批次。" if self.pi_notes else "暂无可回传批次，请采集后重新扫描。"
    )
    self.note.configure(text=note)

  def rotate(self):
    item = self.active
    if (
      item
      and self.table.selection() == (item["batch"],)
      and messagebox.askyesno(
        "确认收尾待机批次",
        f"{item['batch']} 已完成 {item['completed']} 条。现在结束该批次并重新待机吗？\n此操作不会传输或删除原件。",
        default="no",
        parent=self,
      )
    ):
      self.scan(dict(item=item, connection=self.connection))

  def save(self):
    try:
      name = self.name.get().strip()
      if not re.fullmatch(r"[\w-]+", name):
        raise ValueError("任务名称请使用字母、数字、汉字、下划线或连字符")
      ds = self.ds or self.datasets.resolve(strict=True) / name
      if not self.ds and (ds.exists() or ds.is_symlink()):
        raise ValueError("任务已存在，请打开已有在线任务后点击「追加在线批次」")
      selected = self.table.selection()
      if not selected:
        raise ValueError("请选择一个批次")
      batch = selected[0]
      cfg = dict(self.cfg, online=True, x3_only=True, batch=batch)
      if self.direct.get():
        if batch not in self.remote:
          raise ValueError(self.pi_notes.get(batch, "请重新扫描并选择批次。"))
        cfg.update(
          date=batch.split("_")[1],
          pi=self.connection,
          pi_count=self.remote[batch]["episodes"],
          sources=[],
        )
      else:
        root = Path(self.source.get()).resolve(strict=True)
        cfg.pop("pi", None)
        cfg.pop("pi_count", None)
        cfg.update(date=online.batch_date(root, batch), sources=[str(root)])
      if self.ds and self.cfg["date"] != cfg["date"]:
        raise ValueError("不同采集日请新建在线任务")
      jobs.save_settings(ds, cfg)
      self.app.select(ds)
    except (OSError, ValueError, KeyError, TypeError) as exc:
      messagebox.showerror("在线导入", str(exc), parent=self)
      return
    self.destroy()
    self.app.start("check")


def confirm_cleanup(app, state):
  cfg = app.cfg
  ds = app.ds
  name = cfg["batch"]
  count = sum(r["batch"] == name for r in state["rows"])
  if cfg.get("pi"):
    title = "确认清理设备原件"
    target = (
      "树莓派隔离演练副本" if cfg["pi"]["trial"] else "树莓派批次和对应的 X3 SD 卡原片"
    )
    message = (
      f"已归档并核验 {count} 条。是否清理{target}？\n\n"
      f"设备：{cfg['pi']['hostname']}（{cfg['pi']['pi_ip']}）\n批次：{name}\n归档位置：{ds}\n"
      f"树莓派预计释放 {state['source_bytes'] / 2**20:.1f} MiB。\n"
      "归档不含完整 INSV，删除后无法恢复。需要原片用于标定时请选择「否」。"
    )
  else:
    title = "确认清理本地源文件"
    message = (
      f"已归档 {count} 条试次，校验通过。是否清理本地源文件？\n\n"
      f"归档位置：{ds}\n来源：{cfg['sources'][0]}\n批次：{name}\n"
      f"将删除该批次的 raw 原始文件和 aligned 对齐清单，约 {state['source_bytes'] / 2**20:.1f} MiB。\n"
      "保留回传日志和其他批次。此操作无法撤销。"
    )
  if messagebox.askyesno(title, message, default="no", icon="warning", parent=app.root):
    try:
      jobs.launch(ds, "clean_online", expected_config=cfg, confirmed_job=state["job"])
    except (ValueError, OSError) as e:
      messagebox.showerror(title, str(e), parent=app.root)

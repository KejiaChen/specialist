"""Chinese desktop console for local online X3 imports and offline X3 + Vicon processing on the capture workstation."""

import json
import os
import re
import subprocess
import sys
import tempfile
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk
from tkinter.scrolledtext import ScrolledText

if not __package__:
  sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.process_workbench import workbench_jobs as jobs
from scripts.process_workbench.online_archive import RAW
from scripts.process_workbench.online_dialog import LocalImport, confirm_cleanup
from scripts.process_workbench.training_export_dialog import ExportDialog
from scripts.process_workbench.training_export_settings import mother_versions
from scripts.process_workbench.workbench_archive import recorder_details
from scripts.utils import after_processing_exclusions as export_exclusions
from scripts.utils.archive_exclusions import RECORDER_ROOT
from scripts.utils.desktop_fonts import configure_fonts

DATASETS = jobs.ROOT / "datasets"
PREFS = Path.home() / ".config/specialist-workbench/settings.json"
BASE_PROFILE = "三锚点 · 100 mm · 音频"
PROFILE_FIELDS = ("anchors", "size", "boundary", "reference_anchor_id")
PHASES = {
  "check": "检查输入",
  "archive": "数据归档",
  "reconstruct": "X3 重建",
  "pair": "时间配对",
  "score": "Vicon 精度比较",
  "export_mother": "导出母集",
  "export": "导出训练数据",
  "all": "运行全流程",
}
LABELS = {
  "built": "已生成",
  "reused": "已复用",
  "reconstruction_error": "重建失败",
  "skipped": "跳过",
  "pass": "通过",
  "review": "待复核",
  "error": "出错",
  "needs_estimate": "需补轨迹",
  "speed": "线速度",
  "rotation": "角速度",
  "scale_rejected": "尺度检查失败",
  "score_error": "评分失败",
  "state_error": "起止窗口失败",
  "excluded": "已排除",
  "holdout": "独立验证",
  "candidate": "标定",
}
COLS = [
  ("n", "试次", 54),
  ("camera", "X3 主镜头", 233),
  ("vicon", "Vicon 录制", 155),
  ("excluded", "采集排除", 68),
  ("export_excluded", "数据集排除", 88),
  ("archive", "归档", 68),
  ("build", "X3 轨迹", 78),
  ("state", "state", 85),
  ("pair", "配对", 70),
  ("signal", "信号", 65),
  ("offset", "会话偏移 / s", 112),
  ("corr", "相关", 58),
  ("role", "用途", 72),
  ("frames", "帧数", 58),
  ("p50", "P50 / mm", 82),
  ("p90", "P90 / mm", 82),
  ("p99", "P99 / mm", 82),
]


def preferences():
  return jobs.load(PREFS, {})


def save_prefs(**values):
  PREFS.parent.mkdir(parents=True, exist_ok=True)
  data = preferences() | values
  with tempfile.NamedTemporaryFile("w", dir=PREFS.parent, delete=False) as f:
    json.dump(data, f, ensure_ascii=False)
  os.replace(f.name, PREFS)


def open_path(path):
  if not path or not Path(path).exists():
    messagebox.showinfo("打开文件", "本次运行尚无此文件。")
    return
  subprocess.Popen(["xdg-open", str(path)], start_new_session=True)


def show(value):
  return LABELS.get(value, value) or "—"


def offset_display(pair, audio):
  if not audio:
    return show(pair.get("offset_s"))
  value = pair.get("audio_offset_s")
  if value:
    return f"{float(value):+.5f}"
  return "未记录" if pair.get("offset_s") else "—"


def offset_detail(pair):
  if not pair.get("offset_s"):
    return ""
  raw = f"会话偏移 {pair['offset_s']} s"
  if pair.get("audio_offset_s"):
    return f"   ·   开始音响起 {pair['start_onset_s']} s   ·   起音偏移正值表示 Vicon 提前，负值表示滞后   ·   {raw}"
  if pair.get("pairing_window") == "audio":
    return f"   ·   旧结果未记录起音，重新配对后可显示起音偏移   ·   {raw}"
  return ""


class Settings(tk.Toplevel):
  def __init__(self, app, ds, cfg):
    super().__init__(app.root)
    self.app, self.ds = app, ds
    self.title("批次设置")
    self.transient(app.root)
    self.grab_set()
    form = ttk.Frame(self, padding=18)
    form.pack(fill="both", expand=True)
    form.columnconfigure(1, weight=1)
    cfg = dict(cfg, reference_anchor_id=jobs.reference_anchor_id(cfg))
    self.var = {
      k: tk.StringVar(self, value=v)
      for k, v in cfg.items()
      if k not in ("sources", "x3_only")
    }
    header = ttk.Frame(form)
    header.grid(row=0, column=0, columnspan=3, sticky="ew", pady=(0, 12))
    ttk.Label(header, text=ds.name, font=("TkDefaultFont", 15, "bold")).pack(
      side="left"
    )

    self.x3_only = tk.BooleanVar(self, value=cfg.get("x3_only", False))
    self.recorder_path = cfg["recorder"]
    self.vicon_inputs = []
    ttk.Checkbutton(
      header, text="仅 X3（无 Vicon）", variable=self.x3_only, command=self.toggle_vicon
    ).pack(side="right")

    def entry(row, label, key, command=None):
      ttk.Label(form, text=label).grid(
        row=row, column=0, sticky="w", padx=(0, 14), pady=4
      )
      field = ttk.Entry(form, textvariable=self.var[key], width=46)
      field.grid(row=row, column=1, sticky="ew", pady=4)
      if key in ("recorder", "calibration"):
        self.vicon_inputs.append(field)
      if command:
        button = ttk.Button(form, text="选择…", command=command)
        button.grid(row=row, column=2, padx=(6, 0))
        if key == "recorder":
          self.vicon_inputs.append(button)
      return field

    recorder = entry(1, "Vicon recorder 任务", "recorder", self.recorder)
    recorder.bind("<FocusOut>", lambda _: self.refresh_recorder())
    self.recorder_info = ttk.Label(form, wraplength=525)
    self.recorder_info.grid(row=2, column=0, columnspan=3, sticky="w", pady=4)
    self.stem = ttk.Combobox(form, textvariable=self.var["stem"], state="readonly")
    self.stem.grid(row=3, column=1, sticky="ew", pady=4)
    self.date_label = ttk.Label(form, text="X3 录制日期 YYYYMMDD")
    self.date_label.grid(row=3, column=0, sticky="w", padx=(0, 14), pady=4)
    self.date = ttk.Entry(form, textvariable=self.var["date"])
    self.date.grid(row=3, column=1, sticky="ew", pady=4)
    ttk.Label(form, text="X3 原片目录").grid(row=4, column=0, sticky="nw", pady=4)
    self.sources = tk.Listbox(form, height=3, width=46, exportselection=False)
    self.sources.grid(row=4, column=1, sticky="ew")
    for p in cfg["sources"]:
      self.sources.insert("end", p)
    actions = ttk.Frame(form)
    actions.grid(row=4, column=2)
    ttk.Button(actions, text="添加…", command=self.source).pack()
    ttk.Button(actions, text="移除", command=self.remove).pack()
    ttk.Label(
      form,
      text="已归档的试次可留空。整批归档校验通过后，统一清理所选本地来源中的对应原片。",
      wraplength=525,
    ).grid(row=5, column=0, columnspan=3, sticky="w", pady=(4, 10))
    entry(6, "试次范围（空为全部）", "trials")
    entry(7, "人工映射 CSV（可选）", "mapping", self.mapping)
    self.profiles = preferences().get(
      "profiles", {BASE_PROFILE: [jobs.DEFAULT[k] for k in PROFILE_FIELDS]}
    )
    for values in self.profiles.values():
      if len(values) == 3:
        values.append(values[0].split(",", 1)[0])
    self.profile = ttk.Combobox(form, values=list(self.profiles), state="readonly")
    self.profile.grid(row=8, column=1, sticky="ew", pady=5)
    self.profile.bind("<<ComboboxSelected>>", self.use_profile)
    ttk.Label(form, text="现场配置").grid(row=8, column=0, sticky="w")
    ttk.Button(form, text="另存配置…", command=self.save_profile).grid(row=8, column=2)
    entry(9, "锚点 ID（逗号分隔）", "anchors")
    ttk.Label(form, text="世界坐标系参考锚点 ID").grid(
      row=10, column=0, sticky="w", padx=(0, 14), pady=4
    )
    self.reference = ttk.Combobox(
      form, textvariable=self.var["reference_anchor_id"], state="readonly"
    )
    self.reference.grid(row=10, column=1, sticky="ew", pady=4)
    entry(11, "标签内边长 / m", "size")
    ttk.Label(form, text="起止标记").grid(row=12, column=0, sticky="w")
    ttk.Combobox(
      form,
      textvariable=self.var["boundary"],
      values=("audio", "hold-tap"),
      state="readonly",
    ).grid(row=12, column=1, sticky="ew")
    entry(13, "标定编号（空为自动）", "calibration")
    ttk.Button(form, text="保存批次", command=self.save).grid(
      row=14, column=1, sticky="e", pady=(12, 0)
    )
    ttk.Button(form, text="取消", command=self.destroy).grid(
      row=14, column=2, pady=(12, 0)
    )

    self.var["anchors"].trace_add("write", self.refresh_anchors)
    self.refresh_anchors()
    for key in PROFILE_FIELDS:
      self.var[key].trace_add("write", self.refresh_profile)
    self.refresh_profile()
    self.toggle_vicon()

  def toggle_vicon(self):
    for widget in self.vicon_inputs:
      widget.state(["disabled" if self.x3_only.get() else "!disabled"])
    if self.x3_only.get():
      self.stem.grid_remove()
      self.recorder_info.grid_remove()
      self.date_label.grid()
      self.date.grid()
    else:
      self.date_label.grid_remove()
      self.date.grid_remove()
      self.recorder_info.grid()
      self.refresh_recorder()

  def refresh_recorder(self):
    if self.x3_only.get():
      return ""
    path = self.var["recorder"].get().strip()
    previous = self.var["stem"].get() if path == self.recorder_path else ""
    self.recorder_path = path
    self.var["stem"].set("")
    self.var["date"].set("")
    self.stem.grid_remove()
    self.recorder_info.configure(text="选择 Vicon 任务目录后自动识别录制日期和前缀")
    if not path:
      return "请选择 Vicon recorder 任务目录"
    try:
      day, stems = recorder_details(self.ds, path)
    except (ValueError, OSError) as exc:
      self.recorder_info.configure(text=str(exc))
      return str(exc)
    self.var["date"].set(day)
    if len(stems) == 1:
      self.var["stem"].set(stems[0])
      self.recorder_info.configure(text=f"已识别　{day}　·　{stems[0]}")
    else:
      self.recorder_info.configure(
        text=f"已识别　{day}　·　目录中有多组录制，请选择本批前缀"
      )
      self.stem.configure(values=stems)
      self.stem.grid()
      if previous in stems:
        self.var["stem"].set(previous)
    return ""

  def refresh_anchors(self, *_):
    ids = self.var["anchors"].get().strip().split(",")
    choices = list(dict.fromkeys(s for s in ids if jobs.ANCHOR_ID.fullmatch(s)))
    self.reference.configure(values=choices)
    if self.reference.get() not in choices:
      self.reference.set("")

  def refresh_profile(self, *_):
    current = [self.var[k].get().strip() for k in PROFILE_FIELDS]
    self.profile.set(next((k for k, v in self.profiles.items() if v == current), ""))

  def use_profile(self, _event=None):
    values = self.profiles[self.profile.get()]
    for k, v in zip(PROFILE_FIELDS, values, strict=True):
      self.var[k].set(v)

  def save_profile(self):
    cfg = {k: self.var[k].get().strip() for k in PROFILE_FIELDS}
    try:
      jobs.ordered_anchor_ids(cfg)
    except ValueError as exc:
      messagebox.showerror("现场配置", str(exc), parent=self)
      return
    name = simpledialog.askstring("现场配置", "配置名称", parent=self)
    if name:
      self.profiles[name] = [cfg[k] for k in PROFILE_FIELDS]
      save_prefs(profiles=self.profiles)
      self.profile.configure(values=list(self.profiles))
      self.profile.set(name)

  def recorder(self):
    d = filedialog.askdirectory(parent=self, initialdir=RECORDER_ROOT, mustexist=True)
    if d:
      self.var["recorder"].set(d)
      if error := self.refresh_recorder():
        messagebox.showerror("Vicon recorder 任务", error, parent=self)

  def source(self):
    p = filedialog.askdirectory(parent=self, initialdir="/media/umi")
    if p and p not in self.sources.get(0, "end"):
      self.sources.insert("end", p)

  def remove(self):
    for index in reversed(self.sources.curselection()):
      self.sources.delete(index)

  def mapping(self):
    p = filedialog.askopenfilename(parent=self, filetypes=[("映射 CSV", "*.csv")])
    if p:
      self.var["mapping"].set(p)

  def save(self):
    if error := self.refresh_recorder():
      messagebox.showerror("批次设置", error, parent=self)
      return
    if not self.x3_only.get() and not self.var["stem"].get():
      messagebox.showerror(
        "批次设置", "该目录有多组录制，请从下拉列表选择本批前缀", parent=self
      )
      return
    cfg = {k: v.get().strip() for k, v in self.var.items()}
    cfg["x3_only"] = self.x3_only.get()
    cfg["sources"] = list(self.sources.get(0, "end"))
    try:
      jobs.save_settings(self.ds, cfg)
      self.app.select(self.ds)
    except (OSError, ValueError) as exc:
      messagebox.showerror("批次设置", str(exc), parent=self)
      return
    self.destroy()


def confirm_reconstruction(parent, ds, cfg, trials):
  """Return confirmed trial IDs, an empty tuple for reuse, or None for cancel."""
  if not trials:
    return ()
  command = [
    jobs.PYTHON,
    jobs.SCRIPTS / "reconstruct_and_calibrate.py",
    "--list-existing",
    "--dataset",
    ds,
    "--anchor-ids",
    jobs.ordered_anchor_ids(cfg),
    "--anchor-size",
    cfg["size"],
    "--trials",
    *trials,
  ]
  choice = None
  failure = None
  timer = None
  with (
    tempfile.TemporaryFile(mode="w+") as output,
    tempfile.TemporaryFile(mode="w+") as errors,
  ):
    with subprocess.Popen(command, stdout=output, stderr=errors) as scan:
      dialog = tk.Toplevel(parent)
      dialog.title("X3 重建")
      dialog.transient(parent)
      dialog.grab_set()
      body = ttk.Frame(dialog, padding=16)
      body.pack(fill="both", expand=True)
      heading = ttk.Label(body, text="正在检查本批已有的 X3 重建…")
      heading.pack(anchor="w")
      buttons = ttk.Frame(body)
      buttons.pack(side="bottom", anchor="e", pady=(12, 0))
      ttk.Button(buttons, text="取消", command=dialog.destroy).pack(side="right")
      dialog.bind("<Escape>", lambda _event: dialog.destroy())

      def finish(selected):
        nonlocal choice
        choice = selected
        dialog.destroy()

      def poll():
        nonlocal timer, failure
        timer = None
        if scan.poll() is None:
          timer = dialog.after(100, poll)
          return
        if scan.returncode:
          errors.seek(0)
          failure = errors.read().strip() or "读取重建清单失败"
          dialog.destroy()
          return
        output.seek(0)
        try:
          existing = json.load(output)
        except ValueError:
          failure = "无法读取已有轨迹的检查结果"
          dialog.destroy()
          return
        if not existing:
          finish(())
          return
        heading.configure(
          text=f"以下 {len(existing)} 条试次已有符合当前锚点配置的 X3 重建。"
        )
        listing = ScrolledText(
          body,
          width=52,
          height=min(8, (len(existing) + 9) // 10),
          wrap="word",
          font="TkFixedFont",
        )
        listing.pack(fill="both", expand=True, pady=8)
        listing.insert("1.0", "  ".join(existing))
        listing.configure(state="disabled")
        missing = len(trials) - len(existing)
        details = (
          f"另有 {missing} 条缺少轨迹，两种选择都会补建。"
          if missing
          else "本批所有试次均已有轨迹。"
        )
        details += "\n重新生成会另存新版轨迹。"
        if not cfg.get("x3_only"):
          details += "精度比较前需重新进行时间配对。"
        ttk.Label(body, text=details).pack(anchor="w")
        ttk.Button(
          buttons, text="重新生成已有轨迹", command=lambda: finish(existing)
        ).pack(side="right", padx=6)
        reuse = ttk.Button(buttons, text="复用已有轨迹", command=lambda: finish(()))
        reuse.pack(side="right")
        reuse.focus_set()

      timer = dialog.after(0, poll)
      try:
        parent.wait_window(dialog)
      finally:
        if timer is not None:
          parent.after_cancel(timer)
        if scan.poll() is None:
          scan.terminate()
  if failure:
    raise ValueError(failure)
  return choice


class Workbench:
  def __init__(self, root):
    self.root = root
    root.title("Specialist 数据处理")
    root.geometry(
      f"{min(root.winfo_screenwidth() - 30, 1450)}x{min(root.winfo_screenheight() - 80, 825)}"
    )
    configure_fonts(root)
    self.ds = None
    self.export_excluded = set()
    self.state = {}
    self.cfg = {}
    self.token = None
    self.pending_archive = None
    body = ttk.Frame(root, padding=16)
    body.pack(fill="both", expand=True)
    head = ttk.Frame(body)
    head.pack(fill="x")
    self.title = ttk.Label(
      head, text="Specialist 数据处理", font=("TkDefaultFont", 18, "bold")
    )
    self.title.pack(side="left")
    self.settings = ttk.Button(head, text="批次设置", command=self.edit)
    self.settings.pack(side="right")
    ttk.Button(head, text="打开已有批次…", command=self.open).pack(side="right", padx=5)
    ttk.Button(head, text="新建离线批次…", command=self.new).pack(side="right")
    ttk.Button(
      head, text="新建在线任务…", command=lambda: LocalImport(self, DATASETS)
    ).pack(side="right", padx=5)
    ttk.Button(
      head, text="树莓派直传…", command=lambda: LocalImport(self, DATASETS, direct=True)
    ).pack(side="right")
    self.params = ttk.Label(
      body, text="选择已有任务，或从树莓派、本地回传目录、离线 X3 原片新建任务。"
    )
    self.params.pack(fill="x", pady=(8, 16))
    bar = ttk.Frame(body)
    bar.pack(fill="x")
    self.buttons = {}
    for action, title in PHASES.items():
      button = ttk.Button(bar, text=title, command=lambda a=action: self.start(a))
      button.pack(side="right" if action == "all" else "left", padx=(0, 5))
      self.buttons[action] = button
    self.stop_button = ttk.Button(bar, text="停止", command=self.stop)
    self.stop_button.pack(side="right", padx=(0, 5))
    self.status = ttk.Label(body, wraplength=1080)
    self.status.pack(fill="x", pady=(13, 4))
    self.progress = ttk.Progressbar(body, mode="determinate")
    self.progress.pack(fill="x", pady=(0, 13))
    tools = ttk.Frame(body)
    tools.pack(fill="x")
    ttk.Label(tools, text="试次", font=("TkDefaultFont", 12, "bold")).pack(side="left")
    self.issues = tk.BooleanVar()
    ttk.Checkbutton(
      tools, text="只看需处理", variable=self.issues, command=self.render_table
    ).pack(side="left", padx=12)
    self.report = ttk.Button(
      tools, text="预检报告 / 映射模板", command=lambda: self.path("report")
    )
    self.report.pack(side="right")
    self.score = ttk.Button(
      tools, text="评分结果目录", command=lambda: self.path("score")
    )
    self.score.pack(side="right", padx=4)
    area = ttk.Frame(body)
    area.pack(fill="both", expand=True, pady=(5, 3))
    area.columnconfigure(0, weight=1)
    area.rowconfigure(0, weight=1)
    self.table = ttk.Treeview(
      area, columns=[k for k, _, _ in COLS], show="headings", selectmode="extended"
    )
    for k, title, width in COLS:
      self.table.heading(k, text=title)
      self.table.column(k, width=width, minwidth=50, stretch=k in ("camera", "vicon"))
    self.table.grid(row=0, column=0, sticky="nsew")
    for orient in ("horizontal", "vertical"):
      horizontal = orient == "horizontal"
      scroll = ttk.Scrollbar(
        area,
        orient=orient,
        command=self.table.xview if horizontal else self.table.yview,
      )
      scroll.grid(
        row=int(horizontal),
        column=int(not horizontal),
        sticky="ew" if horizontal else "ns",
      )
      self.table.configure(
        **{("xscrollcommand" if horizontal else "yscrollcommand"): scroll.set}
      )
    self.table.tag_configure("issue", foreground="#9a4028")
    self.table.tag_configure("excluded", foreground="#69767c")
    self.table.bind("<<TreeviewSelect>>", lambda _: self.details())
    self.context_menu = tk.Menu(self.root, tearoff=False)
    self.table.bind("<Button-3>", self.trial_menu)
    self.detail = ttk.Label(body, wraplength=1100, justify="left")
    self.detail.pack(fill="x", pady=4)
    foot = ttk.Frame(body)
    foot.pack(fill="x")
    for title, key in [
      ("训练数据目录", "training_export"),
      ("试次原片", "raw"),
      ("轨迹目录", "estimate"),
      ("配对日志", "trial_log"),
      ("重建日志", "reconstruction_log"),
      ("本次运行日志", "log"),
    ]:
      ttk.Button(foot, text=title, command=lambda k=key: self.path(k)).pack(
        side="left", padx=(0, 5)
      )
    self.log_visible = tk.BooleanVar()
    ttk.Checkbutton(
      foot, text="显示后台日志", variable=self.log_visible, command=self.show_log
    ).pack(side="right")
    self.log = tk.Text(
      body, height=7, wrap="none", state="disabled", font="TkFixedFont"
    )
    recent = preferences().get("recent")
    if recent and (Path(recent) / "single/workbench/config.json").is_file():
      self.select(Path(recent))
    self.tick()

  def select(self, ds):
    self.ds = ds.resolve(strict=True)
    self.token = None
    save_prefs(recent=str(self.ds))
    self.refresh()

  def new(self):
    name = simpledialog.askstring(
      "新建批次",
      "任务数据集名称（保存在 Specialist 的 datasets 目录）",
      parent=self.root,
    )
    if not name:
      return
    if not re.fullmatch(r"[\w-]+", name):
      messagebox.showerror("数据集名称", "请使用字母、数字、汉字、下划线或连字符。")
      return
    try:
      path = DATASETS.resolve(strict=True) / name
      if path.exists():
        raise ValueError("数据集已存在，请使用「打开已有批次」。")
      # Created on saving settings, so cancelling the dialog leaves no dataset.
      Settings(self, path, dict(jobs.DEFAULT))
    except (OSError, ValueError) as exc:
      messagebox.showerror("新建批次", str(exc))

  def open(self):
    directory = filedialog.askdirectory(initialdir=DATASETS)
    if not directory:
      return
    ds = Path(directory).resolve()
    if (ds / "single/workbench/config.json").exists():
      self.select(ds)
      return
    if not (ds / "single/raw").is_dir():
      messagebox.showerror("打开已有批次", "请选择包含 single/raw 的任务根目录。")
      return
    cfg = dict(jobs.DEFAULT)
    csvs = sorted((ds / "single/raw/vicon").glob("*_??????_???.csv"))
    if csvs:
      stem, date, _ = csvs[0].stem.rsplit("_", 2)
      cfg.update(
        stem=f"{stem}_{date}",
        date="20" + date,
        recorder=str(RECORDER_ROOT / f"20{date[:2]}-{date[2:4]}-{date[4:]}"),
        trials=",".join(p.stem[-3:] for p in csvs),
      )
    else:
      dates = {
        p.name.split("_")[1] for p in (ds / "single/raw/x3").glob("trial_??????_???")
      }
      # Loose INSV files are a new import. Only archived X3 trials imply X3-only mode.
      cfg["x3_only"] = bool(dates)
      if len(dates) == 1:
        cfg["date"] = "20" + dates.pop()
    Settings(self, ds, cfg)

  def edit(self):
    if self.ds:
      if self.cfg.get("online"):
        LocalImport(self, DATASETS, append=True, direct=bool(self.cfg.get("pi")))
      else:
        Settings(self, self.ds, self.cfg)

  def start(self, action):
    try:
      if action in ("export", "export_mother"):
        ExportDialog(self, mother=action == "export_mother")
        return
      if action == "reconstruct":
        trials = [r["trial"] for r in self.state.get("rows", []) if not r["excluded"]]
        cfg = self.cfg
        selection = confirm_reconstruction(self.root, self.ds, cfg, trials)
        if selection is None:
          return
        jobs.launch(self.ds, action, regenerate=selection, expected_config=cfg)
      else:
        run = jobs.launch(self.ds, action, expected_config=self.cfg)
        if action == "archive" and self.cfg.get("online"):
          self.pending_archive = str(run)
      self.refresh()
    except (OSError, ValueError) as exc:
      messagebox.showerror("启动任务", str(exc))

  def stop(self):
    try:
      jobs.request_stop(self.ds, Path(self.state["job"]))
      self.refresh()
    except (OSError, ValueError) as exc:
      messagebox.showerror("停止任务", str(exc))

  def tick(self):
    try:
      self.refresh()
    finally:
      self.root.after(650, self.tick)

  def refresh(self):
    active = bool(self.ds and jobs.busy(self.ds))
    stopping = bool(self.ds and jobs.stopping(self.ds))
    work = jobs.location(self.ds) if self.ds else None
    files = [work / k for k in ("config.json", "state.json")] if work else []
    if self.ds:
      files.append(self.ds / export_exclusions.MANIFEST)
    mothers = mother_versions(self.ds) if self.ds else []
    token = (
      self.ds,
      tuple(mothers),
      active,
      stopping,
      *(p.stat().st_mtime_ns if p.exists() else 0 for p in files),
    )
    if token != self.token:
      self.token = token
      try:
        self.export_excluded = (
          export_exclusions.read_exclusions(self.ds) if self.ds else set()
        )
      except (OSError, ValueError) as exc:
        self.export_excluded = None
        messagebox.showerror("读取数据集排除表", str(exc), parent=self.root)
      self.cfg = jobs.load(files[0], {}) if files else {}
      self.state = jobs.load(files[1], {}) if files else {}
      s = self.state
      online = self.cfg.get("online")
      self.settings.configure(text="追加在线批次…" if online else "批次设置")
      paired = not self.cfg.get("x3_only")
      if self.ds:
        mode = "X3 + Vicon" if paired else "仅 X3"
        calibration = (
          f"   ·   标定 {self.cfg['calibration'] or '自动'}" if paired else ""
        )
        self.title.configure(text=self.ds.name)
        self.params.configure(
          text=(
            f"{mode}   ·   锚点 {self.cfg['anchors']}"
            f"   ·   世界参考锚点 {jobs.reference_anchor_id(self.cfg)}"
            f"   ·   边长 {self.cfg['size']} m   ·   {self.cfg['boundary']}{calibration}    |    {self.ds}"
          )
        )
      if online:
        self.params.configure(
          text=f"{'树莓派直传' if self.cfg.get('pi') else '本地在线'} · {self.cfg['date']} · {self.cfg['batch']}    |    {self.ds}"
        )
      available = dict(
        export=bool(mothers),
        export_mother=bool(s.get("archived") and s.get("build")),
        check=True,
        all=True,
        archive=s.get("prepared"),
        reconstruct=s.get("archived"),
        pair=paired and s.get("archived"),
        score=paired and s.get("pair_ready") and s.get("build"),
      )
      if online:
        available = {k: v and k in ("check", "archive") for k, v in available.items()}
      for k, b in self.buttons.items():
        b.configure(
          state="normal" if self.ds and not active and available[k] else "disabled"
        )
      self.stop_button.configure(
        state="normal" if active and not stopping and s.get("job") else "disabled"
      )
      self.settings.configure(state="normal" if self.ds and not active else "disabled")
      self.score.configure(state="normal" if s.get("score") else "disabled")
      self.report.configure(state="normal" if s.get("report") else "disabled")
      msg = s.get("message") or ("请先检查输入，或运行全流程。" if self.ds else "")
      if online and not s.get("message"):
        msg = "请先检查输入。当前在线任务支持归档，重建与导出尚未开放。"
      if stopping:
        msg = "正在停止当前任务及子进程…"
      elif active:
        msg = f"{s.get('phase', '启动')}  {s.get('current', '')}"
        if s.get("total"):
          unit = " 条试次" if self.cfg.get("pi") else ""
          msg += f"    已完成 {s.get('done', 0)} / {s['total']}{unit}"
      elif s.get("status") == "running":
        msg = "上次任务已中断，可重新运行该阶段。"
      if s.get("status") == "failed":
        msg = "需处理 · " + msg
      if s.get("pairs"):
        bad = sum(r["status"] != "pass" for r in s["pairs"].values())
        msg += f"    |    配对需处理 {bad} 条"
      self.status.configure(text=msg)
      self.progress.configure(maximum=max(1, s.get("total", 0)), value=s.get("done", 0))
      self.render_table()
      if (
        not active
        and online
        and self.pending_archive
        and self.pending_archive == s.get("job")
      ):
        self.pending_archive = None
        if s.get("status") == "done" and s.get("cleanup_key"):
          confirm_cleanup(self, s)
    if self.log_visible.get():
      self.show_log()

  def render_table(self):
    selected = self.table.selection()
    focus = self.table.focus()
    self.table.delete(*self.table.get_children())
    s = self.state
    pairs = s.get("pairs", {})
    # Keep session offsets legible when opening a pre-onset batch.
    audio = self.cfg.get("boundary") == "audio" and (
      not pairs or any("audio_offset_s" in p for p in pairs.values())
    )
    self.table.heading("offset", text="起音偏移 / s" if audio else "会话偏移 / s")
    online = self.cfg.get("online")
    self.table.configure(
      displaycolumns=("n", "camera", "archive", "frames", "export_excluded")
      if online
      else "#all"
    )
    self.table.heading("camera", text="原批次 / 片段" if online else "X3 主镜头")
    for row in s.get("rows", []):
      n = row["trial"]
      pair = pairs.get(n, {})
      result = s.get("result", {}).get(n, {})
      build = s.get("build_rows", {}).get(n, {})
      problem = (
        row.get("issue")
        or (build and not build.get("state_rrd"))
        or pair.get("status") not in (None, "pass")
        or result.get("status") not in (None, "pass")
      )
      if self.issues.get() and not problem:
        continue
      values = [
        n,
        row["x3_front"],
        row["recording"] or "—",
        "是" if row["excluded"] else "—",
        "读取失败"
        if self.export_excluded is None
        else "是"
        if n in self.export_excluded
        else "—",
        "已归档" if row.get("archived") else ("待核对" if row.get("issue") else "—"),
        show(build.get("reconstruction")),
        show(build.get("state_status")),
        show(pair.get("status")),
        show(pair.get("signal")),
        offset_display(pair, audio),
        show(pair.get("corr")),
        show(result.get("stage")),
        row["frames"] if online else show(result.get("full_frames")),
      ]
      values += [
        f"{float(result[k]):.2f}" if result.get(k) else "—"
        for k in ("full_p50_mm", "full_p90_mm", "full_p99_mm")
      ]
      self.table.insert(
        "",
        "end",
        iid=n,
        values=values,
        tags=("issue" if problem else "excluded" if row["excluded"] else "",),
      )
    self.table.selection_set([n for n in selected if self.table.exists(n)])
    if focus and self.table.exists(focus):
      self.table.focus(focus)
    self.details()

  def trial_menu(self, event):
    row = self.table.identify_row(event.y)
    if not row or self.table.identify_region(event.x, event.y) not in ("tree", "cell"):
      return
    if row not in self.table.selection():
      self.table.selection_set(row)
      self.table.focus(row)
    selected = self.table.selection()
    exclude = self.export_excluded is None or not set(selected) <= self.export_excluded
    menu = self.context_menu
    menu.delete(0, "end")
    menu.add_command(
      label="标记为排除（生成数据集时跳过）" if exclude else "取消数据集排除",
      state="normal" if self.export_excluded is not None else "disabled",
      command=lambda: self.mark_trials(selected, exclude),
    )
    menu.add_command(
      label="查看重建",
      state="normal"
      if len(selected) == 1 and not self.cfg.get("online")
      else "disabled",
      command=lambda: self.view_reconstruction(selected[0]),
    )
    try:
      menu.tk_popup(event.x_root, event.y_root)
    finally:
      menu.grab_release()
    return "break"

  def mark_trials(self, selected, exclude):
    try:
      export_exclusions.update_exclusions(self.ds, selected, exclude=exclude)
      self.token = None
      self.refresh()
    except (OSError, ValueError) as exc:
      messagebox.showerror("数据集排除", str(exc), parent=self.root)

  def view_reconstruction(self, trial):
    command = [
      jobs.PYTHON,
      jobs.SCRIPTS / "reconstruct_and_calibrate.py",
      "--view",
      "--dataset",
      self.ds,
      "--anchor-ids",
      jobs.ordered_anchor_ids(self.cfg),
      "--anchor-size",
      self.cfg["size"],
      "--trials",
      trial,
    ]
    log = tempfile.TemporaryFile(mode="w+")
    try:
      viewer = subprocess.Popen(command, stdout=log, stderr=log, start_new_session=True)
    except OSError as exc:
      log.close()
      messagebox.showerror("查看重建", str(exc), parent=self.root)
      return

    def check():
      if viewer.poll() is None:
        self.root.after(750, check)
        return
      try:
        if viewer.returncode:
          log.seek(0)
          messagebox.showerror(
            f"查看重建 · {trial}", log.read()[-1500:], parent=self.root
          )
      finally:
        log.close()

    check()

  def details(self):
    ids = self.table.selection()
    if not ids:
      self.detail.configure(text="")
      return
    if len(ids) > 1:
      self.detail.configure(text=f"已选中 {len(ids)} 条试次")
      return
    n = ids[0]
    row = next((r for r in self.state.get("rows", []) if r["trial"] == n), {})
    result = self.state.get("result", {}).get(n, {})
    pair = self.state.get("pairs", {}).get(n, {})
    offset = offset_detail(pair)
    if pair.get("overlap_fraction"):
      offset += f"   ·   重叠 {float(pair['overlap_fraction']):.1%}"
    if pair.get("peak_ratio"):
      if float(pair["second_corr"]) <= 0:
        offset += "   ·   无正相关次峰"
      else:
        offset += f"   ·   峰值比 {float(pair['peak_ratio']):.2f}"
    self.detail.configure(
      text=f"{n}   {row.get('issue') or row.get('x3_front', '')}   ·   {row.get('recording', '')}   {show(result['status']) if result else ''}{offset}"
    )

  def path(self, key):
    s = self.state
    if key in ("report", "score", "training_export"):
      open_path(s.get(key))
    elif key == "log":
      if s.get("job"):
        open_path(Path(s["job"]) / "worker.log")
    elif self.table.selection():
      n = self.table.selection()[0]
      if key == "raw":
        if self.cfg.get("online"):
          row = next(r for r in s["rows"] if r["trial"] == n)
          base = (
            self.ds / RAW if row["archived"] else Path(self.cfg["sources"][0]) / "raw"
          )
          open_path(base / row["batch"] / row["clip"])
          return
        open_path(self.ds / f"single/raw/x3/trial_{self.cfg['date'][2:]}_{n}")
      elif key == "trial_log":
        if n in s.get("pair_runs", {}):
          logs = Path(s["pair_runs"][n]) / "logs"
          sync = logs / f"{n}_sync.log"
          open_path(sync if sync.exists() else logs / f"{n}_process.log")
      elif key in ("estimate", "reconstruction_log"):
        run = s.get("build") or s.get("score")
        if run:
          if key == "reconstruction_log":
            open_path(Path(run) / "logs" / f"{n}_reconstruction.log")
            return
          rows = jobs.read_table(Path(run) / "reconstruction.csv")[1]
          estimate = rows.get(n, {}).get("estimate")
          open_path(Path(estimate).parent if estimate else None)

  def show_log(self):
    if not self.log_visible.get():
      self.log.pack_forget()
      return
    self.log.pack(fill="x", pady=(5, 0))
    path = Path(self.state.get("job", "")) / "worker.log"
    text = ""
    if path.is_file():
      with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - 8192))
        text = f.read().decode(errors="replace")
    self.log.configure(state="normal")
    self.log.delete("1.0", "end")
    self.log.insert("end", text)
    self.log.see("end")
    self.log.configure(state="disabled")


if __name__ == "__main__":
  root = tk.Tk()
  Workbench(root)
  root.mainloop()

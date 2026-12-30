"""Chinese desktop console for local online X3 imports and offline X3 + Vicon processing on the capture workstation."""

import json
import math
import os
import re
import subprocess
import sys
import tempfile
import tkinter as tk
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tkinter import filedialog, font, messagebox, simpledialog, ttk
from tkinter.scrolledtext import ScrolledText

if not __package__:
  sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.process_workbench.core import devices as capture
from scripts.process_workbench.core import jobs
from scripts.process_workbench.ingestion.offline_archive import recorder_details
from scripts.process_workbench.ingestion.online_archive import RAW
from scripts.process_workbench.training.settings import mother_versions
from scripts.process_workbench.ui.device_dialog import DeviceDialog
from scripts.process_workbench.ui.online_dialog import LocalImport, confirm_cleanup
from scripts.process_workbench.ui.training_export_dialog import ExportDialog
from scripts.process_workbench.vicon import quality as vicon_quality
from scripts.process_workbench.vicon import report as vicon_report
from scripts.utils import after_processing_exclusions as export_exclusions
from scripts.utils.archive_exclusions import RECORDER_ROOT
from scripts.utils.desktop_fonts import configure_fonts

DATASETS = jobs.ROOT / "datasets"
PREFS = Path.home() / ".config/specialist-workbench/settings.json"
BASE_PROFILE = "三锚点 · 100 mm · 音频"
PROFILE_FIELDS = jobs.X3_FIELDS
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
  "scale_rejected": "尺度超限",
  "pairing_review": "配对待复核",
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
  ("state", "状态轨迹", 90),
  ("pair", "配对", 70),
  ("signal", "信号", 65),
  ("start_delta", "起始差 / ms", 102),
  ("offset", "会话偏移 / s", 112),
  ("corr", "相关系数", 80),
  ("role", "用途", 68),
  ("frames", "帧数", 58),
  ("p50", "P50 / mm", 82),
  ("p90", "P90 / mm", 82),
  ("p99", "P99 / mm", 82),
  ("status", "严格评估", 88),
  ("grade", "训练等级", 78),
  ("scale", "拟合尺度", 78),
  ("evaluated", "评估帧数", 74),
  ("rmse", "RMSE / mm", 94),
]


OVERVIEW = "试次概览"
PAIRING = "时间配对"
ACCURACY = "Vicon 精度"
ERROR_KEYS = ("rmse_mm", "p50_mm", "p90_mm", "p99_mm")


def score_data(state):
  """Read only the current run. Earlier runs can lack diagnostic files."""
  if not state.get("score") or not state.get("result"):
    return {}, {}
  folder = Path(state["score"])
  try:
    rows = vicon_report.verified_rows(
      state, jobs.read_table(folder / "diagnostics.csv")[1]
    )
  except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
    print(f"无法读取 Vicon 诊断数据 · {exc}", file=sys.stderr)
    return {}, {}
  try:
    metrics = jobs.load(folder / "metrics.json", {})
    groups = {}
    for key in ("passed_holdouts", "all_holdouts"):
      group = metrics.get(key)
      if group:
        trials = [
          r
          for r in rows.values()
          if r["stage"] == "holdout"
          and (key == "all_holdouts" or r["status"] == "pass")
        ]
        if group["trials"] != len(trials) or group["frames"] != sum(
          int(r["frames"]) for r in trials
        ):
          continue
        groups[key] = [f"{group[k]:.2f}" for k in ERROR_KEYS]
        groups[key].insert(0, f"{group['trials']} 条  ·  {group['frames']} 帧")
    return groups, rows
  except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
    print(f"无法读取 Vicon 汇总指标 · {exc}", file=sys.stderr)
    return {}, rows


def score_summary(state):
  results = state["result"]
  calibration = next(
    (
      r.get("calibration_trial") for r in results.values() if r.get("calibration_trial")
    ),
    None,
  )
  accepted = sum(
    r.get("stage") == "holdout" and r.get("status") == "pass" for r in results.values()
  )
  rejected = sum(r.get("status") == "scale_rejected" for r in results.values())
  failed = sum(
    r.get("reconstruction") == "reconstruction_error"
    for r in state.get("build_rows", {}).values()
  )
  parts = [f"共 {len(state.get('rows', []))} 条"]
  if calibration:
    parts.append(f"标定 {calibration}")
  parts.append(f"独立验证通过 {accepted} 条")
  if rejected:
    parts.append(f"尺度超限 {rejected} 条")
  if failed:
    parts.append(f"重建失败 {failed} 条")
  return "    ·    ".join(parts)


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


def online_start_delta(pair, build):
  """Vicon time at the first X3 state pose, in ms. Positive means Vicon started earlier."""
  if pair.get("status") != "pass" or pair.get("online_key") != build.get("online_key"):
    return "—"
  try:
    delta = 1000 * (float(build["state_start_s"]) + float(pair["offset_s"]))
  except (KeyError, TypeError, ValueError):
    return "—"
  return f"{delta:+.1f}" if math.isfinite(delta) else "—"


def offset_detail(pair):
  if not pair.get("offset_s"):
    return ""
  raw = f"会话偏移 {pair['offset_s']} s"
  if pair.get("audio_offset_s"):
    return f"   ·   开始音响起 {pair['start_onset_s']} s   ·   起音偏移正值表示 Vicon 提前，负值表示滞后   ·   {raw}"
  if pair.get("pairing_window") == "audio":
    return f"   ·   旧结果未记录起音，重新配对后可显示起音偏移   ·   {raw}"
  return ""


def x3_profiles():
  profiles = preferences().get("profiles", {})
  for values in profiles.values():
    if len(values) == 3:
      values.append(values[0].split(",", 1)[0])
  for name, ids in ((BASE_PROFILE, "0,1,2"), ("四锚点-100mm-音频", "0,1,2,3")):
    values = [ids, "0.100", "audio", "0"]
    if values not in profiles.values():
      profiles.setdefault(name, values)
  return profiles


class X3Fields(tk.Toplevel):
  """Shared by offline batch setup and the reconstruction dialog."""

  def add_fields(self, form, row, *, online=False, realigned=False):
    self.online = online
    self.profiles = x3_profiles()
    self.add_profiles(form, row)
    for i, (key, label) in enumerate(
      (
        ("anchors", "锚点 ID（逗号分隔）"),
        ("reference_anchor_id", "世界坐标系参考锚点 ID"),
        ("size", "标签内边长 / m"),
        ("boundary", "起止标记"),
      ),
      row + 1,
    ):
      ttk.Label(form, text=label).grid(
        row=i, column=0, sticky="w", padx=(0, 14), pady=4
      )
      if key == "reference_anchor_id":
        field = self.reference = ttk.Combobox(
          form, textvariable=self.var[key], state="readonly"
        )
      elif key == "boundary" and online:
        text = capture.CONTINUOUS if realigned else capture.RECORDED
        field = ttk.Label(form, text=text)
      elif key == "boundary":
        field = ttk.Frame(form)
        ttk.Combobox(
          field,
          width=11,
          textvariable=self.var[key],
          values=("audio", "hold-tap"),
          state="readonly",
        ).pack(side="left")
        ttk.Label(field, text="audio 使用开始音和结束音").pack(side="left", padx=8)
      else:
        field = ttk.Entry(form, textvariable=self.var[key], width=32)
      field.grid(row=i, column=1, sticky="ew", pady=4)
    self.var["anchors"].trace_add("write", self.refresh_anchors)
    self.refresh_anchors()
    for key in PROFILE_FIELDS:
      self.var[key].trace_add("write", self.refresh_profile)
    self.refresh_profile()

  def add_profiles(self, form, row):
    self.profile = ttk.Combobox(form, values=list(self.profiles), state="readonly")
    self.profile.grid(row=row, column=1, sticky="ew", pady=5)
    self.profile.bind("<<ComboboxSelected>>", self.use_profile)
    ttk.Label(form, text="现场配置").grid(row=row, column=0, sticky="w")
    ttk.Button(form, text="另存配置…", command=self.save_profile).grid(
      row=row, column=2
    )

  def options(self):
    return {k: self.var[k].get().strip() for k in PROFILE_FIELDS}

  def refresh_anchors(self, *_):
    ids = self.var["anchors"].get().strip().split(",")
    choices = list(dict.fromkeys(s for s in ids if jobs.ANCHOR_ID.fullmatch(s)))
    self.reference.configure(values=choices)
    if self.reference.get() not in choices:
      self.reference.set("")

  def refresh_profile(self, *_):
    current = self.options()
    for name, values in self.profiles.items():
      if all(
        current[k] == v
        for k, v in zip(PROFILE_FIELDS, values, strict=True)
        if not (self.online and k == "boundary")
      ):
        self.profile.set(name)
        return
    self.profile.set("")

  def use_profile(self, _event=None):
    values = self.profiles[self.profile.get()]
    for k, v in zip(PROFILE_FIELDS, values, strict=True):
      if not (self.online and k == "boundary"):
        self.var[k].set(v)

  def save_profile(self):
    cfg = self.options()
    try:
      jobs.validate_x3(cfg)
      name = simpledialog.askstring("现场配置", "配置名称", parent=self)
      if not name or not name.strip():
        return
      name = name.strip()
      if name in self.profiles and not messagebox.askyesno(
        "现场配置", f"覆盖已有配置「{name}」？", parent=self
      ):
        return
      values = [cfg[k] for k in PROFILE_FIELDS]
      if self.online and name in self.profiles:
        values[2] = self.profiles[name][2]
      profiles = self.profiles | {name: values}
      save_prefs(profiles=profiles)
      self.profiles = profiles
      self.reload_profiles()
      self.profile.set(name)
    except (OSError, ValueError) as exc:
      messagebox.showerror("现场配置", str(exc), parent=self)

  def reload_profiles(self):
    self.profile.configure(values=list(self.profiles))


class Settings(X3Fields):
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
    self.devices = cfg.pop("devices", None)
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
    if self.devices:
      ttk.Label(header, text=capture.summary(self.devices)).pack(
        side="right", padx=(18, 0)
      )
    else:
      ttk.Checkbutton(
        header,
        text="仅 X3（无 Vicon）",
        variable=self.x3_only,
        command=self.toggle_vicon,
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
      text="已归档的试次可留空。归档后保留树莓派回传目录中的原片。"
      if self.devices and self.devices["x3"] == "pi"
      else "已归档的试次可留空。整批归档校验通过后，统一清理所选本地来源中的对应原片。",
      wraplength=525,
    ).grid(row=5, column=0, columnspan=3, sticky="w", pady=(4, 10))
    entry(6, "试次范围（空为全部）", "trials")
    entry(7, "人工映射 CSV（可选）", "mapping", self.mapping)
    self.add_fields(form, 8)
    entry(13, "标定编号（空为自动）", "calibration")
    ttk.Button(form, text="保存批次", command=self.save).grid(
      row=14, column=1, sticky="e", pady=(12, 0)
    )
    ttk.Button(form, text="取消", command=self.destroy).grid(
      row=14, column=2, pady=(12, 0)
    )

    self.toggle_vicon()
    if self.devices and self.x3_only.get():
      for row in (1, 13):
        for widget in form.grid_slaves(row=row):
          widget.grid_remove()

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
    if self.devices:
      cfg["devices"] = self.devices
    cfg["x3_only"] = self.x3_only.get()
    cfg["sources"] = list(self.sources.get(0, "end"))
    try:
      jobs.save_settings(self.ds, cfg)
      self.app.select(self.ds)
    except (OSError, ValueError) as exc:
      messagebox.showerror("批次设置", str(exc), parent=self)
      return
    self.destroy()


class ReconstructionDialog(X3Fields):
  """Preview compatible trajectories for the draft settings before starting."""

  def __init__(self, parent, ds, cfg, trials):
    super().__init__(parent)
    self.ds, self.trials = ds, trials
    self.choice = self.timer = self.scan = None
    self.files = ExitStack()
    self.title("X3 重建")
    self.transient(parent)
    self.grab_set()
    self.bind("<Escape>", lambda _: self.destroy())
    form = ttk.Frame(self, padding=16)
    form.pack(fill="both", expand=True)
    form.columnconfigure(1, weight=1)
    fields = dict(cfg, reference_anchor_id=jobs.reference_anchor_id(cfg))
    self.var = {k: tk.StringVar(self, value=fields[k]) for k in PROFILE_FIELDS}
    self.initial = self.options()
    self.add_fields(
      form, 0, online=bool(cfg.get("online")), realigned=capture.continuous(cfg)
    )
    ttk.Separator(form).grid(row=5, columnspan=2, sticky="ew", pady=10)
    self.status = ttk.Label(form)
    self.status.grid(row=6, columnspan=2, sticky="w")
    self.listing = ScrolledText(
      form, width=54, height=3, wrap="word", font="TkFixedFont", state="disabled"
    )
    self.listing.grid(row=7, columnspan=2, sticky="nsew", pady=6)
    form.rowconfigure(7, weight=1)
    note = "重新生成会另存新版轨迹，保留原有版本。"
    if cfg.get("online"):
      note = "CPU 光流最多同时重建两条试次。\n" + note
    if not cfg.get("x3_only"):
      note += "重新生成后需重新配对 Vicon。"
    ttk.Label(form, text=note).grid(row=8, columnspan=2, sticky="w")
    buttons = ttk.Frame(form)
    buttons.grid(row=9, columnspan=2, sticky="e", pady=(14, 0))
    ttk.Button(buttons, text="取消", command=self.destroy).pack(side="right")
    self.regenerate = ttk.Button(
      buttons, text="重新生成全部", command=lambda: self.finish(True)
    )
    self.regenerate.pack(side="right", padx=6)
    self.start = ttk.Button(
      buttons, text="开始重建", command=lambda: self.finish(False)
    )
    self.start.pack(side="right")
    for var in self.var.values():
      var.trace_add("write", self.schedule)
    self.schedule()
    self.update_idletasks()
    x = parent.winfo_rootx() + (parent.winfo_width() - self.winfo_reqwidth()) // 2
    y = parent.winfo_rooty() + (parent.winfo_height() - self.winfo_reqheight()) // 2
    self.geometry(f"+{max(0, x)}+{max(0, y)}")

  def restore(self):
    for key, value in self.initial.items():
      self.var[key].set(value)

  def add_profiles(self, form, row):
    box = ttk.Frame(form)
    box.grid(row=row, columnspan=2, sticky="ew", pady=(0, 10))
    ttk.Label(
      box, text=f"现场配置   ·   {len(self.trials)} 条试次", font="TkHeadingFont"
    ).pack(side="top", anchor="w")
    controls = ttk.Frame(box)
    controls.pack(side="bottom", fill="x", pady=(5, 0))
    ttk.Button(controls, text="另存配置…", command=self.save_profile).pack(side="right")
    ttk.Button(controls, text="恢复本批参数", command=self.restore).pack(
      side="right", padx=6
    )
    self.change = ttk.Label(controls, foreground="#8a4700")
    self.change.pack(side="left")
    self.profile = tk.StringVar(self)
    columns = [
      ("name", "配置名称", 218),
      ("ids", "Tag ID", 120),
      ("ref", "参考锚点", 92),
      ("size", "边长 / m", 95),
    ]
    if not self.online:
      columns.append(("boundary", "起止标记", 100))
    self.table = ttk.Treeview(
      box,
      columns=[k for k, _, _ in columns],
      show="headings",
      selectmode="browse",
      height=min(5, max(2, len(self.profiles))),
    )
    scale = max(1, font.nametofont("TkDefaultFont").measure("锚点") / 28)
    for key, title, width in columns:
      self.table.heading(key, text=title, anchor="w")
      self.table.column(key, width=round(width * scale), anchor="w")
    scroll = ttk.Scrollbar(box, command=self.table.yview)
    self.table.configure(yscrollcommand=scroll.set)
    scroll.pack(side="right", fill="y")
    self.table.pack(side="left", fill="x", expand=True)
    self.reload_profiles()
    self.table.bind("<<TreeviewSelect>>", self.select_profile)
    self.profile.trace_add("write", self.highlight_profile)

  def reload_profiles(self):
    self.table.delete(*self.table.get_children())
    for name, (ids, size, boundary, ref) in self.profiles.items():
      values = [name, ids, ref, size]
      if not self.online:
        values.append(boundary)
      self.table.insert("", "end", iid=name, values=values)

  def highlight_profile(self, *_):
    name = self.profile.get()
    if name:
      self.table.selection_set(name)
      self.table.see(name)
    else:
      self.table.selection_remove(*self.table.selection())

  def select_profile(self, _event):
    selected = self.table.selection()
    if selected and selected[0] != self.profile.get():
      self.profile.set(selected[0])
      self.use_profile()

  def cancel_scan(self):
    if self.timer is not None:
      self.after_cancel(self.timer)
      self.timer = None
    if self.scan is not None:
      if self.scan.poll() is None:
        self.scan.terminate()
      self.scan.wait()
      self.scan = None
    self.files.close()

  def destroy(self):
    self.cancel_scan()
    super().destroy()

  def schedule(self, *_):
    self.cancel_scan()
    self.existing = None
    before = self.initial["reference_anchor_id"]
    after = self.var["reference_anchor_id"].get()
    self.change.configure(
      text=f"世界参考锚点将从 {before} 改为 {after}"
      if after and before != after
      else ""
    )
    self.start.configure(state="disabled", text="开始重建")
    self.regenerate.configure(state="disabled")
    self.listing.configure(state="normal")
    self.listing.delete("1.0", "end")
    self.listing.configure(state="disabled")
    if not self.trials:
      self.status.configure(text="本批没有可重建的试次。")
      return
    try:
      jobs.validate_x3(self.options())
    except ValueError as exc:
      self.status.configure(text=str(exc))
      return
    self.status.configure(text="正在检查与当前参数匹配的已有轨迹…")
    self.timer = self.after(220, self.check_existing)

  def check_existing(self):
    self.timer = None
    cfg = self.options()
    command = [
      jobs.PYTHON,
      jobs.SCRIPTS / "reconstruct_and_calibrate.py",
      "--list-existing",
      "--dataset",
      self.ds,
      "--anchor-ids",
      jobs.ordered_anchor_ids(cfg),
      "--anchor-size",
      cfg["size"],
      "--state-boundary",
      cfg["boundary"],
      "--trials",
      *self.trials,
    ]
    try:
      self.output = self.files.enter_context(tempfile.TemporaryFile(mode="w+"))
      self.errors = self.files.enter_context(tempfile.TemporaryFile(mode="w+"))
      self.scan = subprocess.Popen(command, stdout=self.output, stderr=self.errors)
    except OSError as exc:
      self.cancel_scan()
      self.status.configure(text=f"无法检查已有轨迹：{exc}")
      return
    self.poll()

  def poll(self):
    self.timer = None
    if self.scan.poll() is None:
      self.timer = self.after(100, self.poll)
      return
    try:
      if self.scan.returncode:
        self.errors.seek(0)
        raise ValueError(self.errors.read().strip() or "读取重建清单失败")
      self.output.seek(0)
      existing = json.load(self.output)
      if not isinstance(existing, list) or any(n not in self.trials for n in existing):
        raise ValueError("已有轨迹清单与当前试次不匹配")
    except (OSError, ValueError) as exc:
      self.status.configure(text="无法检查已有轨迹，请核对参数和归档。")
      self.show_list(str(exc))
      return
    finally:
      self.cancel_scan()
    self.existing = existing
    missing = len(self.trials) - len(existing)
    self.status.configure(text=f"可复用 {len(existing)} 条轨迹，需新建 {missing} 条。")
    self.show_list(
      "可复用试次  " + "  ".join(existing)
      if existing
      else "没有匹配的轨迹，将按当前参数重建全部试次。"
    )
    if existing:
      self.regenerate.configure(state="normal")
      self.start.configure(text="复用并补建" if missing else "复用已有轨迹")
    self.start.configure(state="normal")

  def show_list(self, text):
    self.listing.configure(state="normal")
    self.listing.insert("1.0", text)
    self.listing.configure(state="disabled")

  def finish(self, regenerate):
    if self.existing is not None:
      self.choice = self.options(), self.existing if regenerate else ()
      self.destroy()


def confirm_reconstruction(parent, ds, cfg, trials):
  dialog = ReconstructionDialog(parent, ds, cfg, trials)
  parent.wait_window(dialog)
  return dialog.choice


class Workbench:
  def __init__(self, root):
    self.root = root
    root.title("Specialist 数据处理")
    family = configure_fonts(root) or font.nametofont("TkDefaultFont").actual("family")
    style = ttk.Style(root)
    size = max(10, font.nametofont("TkDefaultFont").actual("size"))
    body_font = (family, size + 1)
    # Tk scales point sizes but leaves geometries and Treeview column widths in pixels.
    text_font = font.Font(root, font=body_font)
    self.scale = max(1.0, text_font.measure("试次") / 32)
    screen_w, screen_h = root.winfo_screenwidth() - 30, root.winfo_screenheight() - 80
    width = min(screen_w, round(1450 * self.scale))
    height = min(screen_h, round(825 * self.scale))
    root.geometry(f"{width}x{height}")
    root.minsize(
      min(width, round(930 * self.scale)), min(height, round(560 * self.scale))
    )
    bold = (family, size, "bold")
    style.configure(
      "Trials.Treeview",
      font=body_font,
      rowheight=text_font.metrics("linespace") + round(10 * self.scale),
      background="white",
      fieldbackground="white",
      foreground="#203449",
      borderwidth=0,
    )
    style.configure("Trials.Treeview.Heading", font=bold, padding=(2, 5))
    style.map(
      "Trials.Treeview",
      background=[("selected", "#22577a")],
      foreground=[("selected", "white")],
    )
    style.configure("View.Toolbutton", font=bold, padding=(13, 6))
    style.map(
      "View.Toolbutton",
      background=[("selected", "#22577a"), ("active", "#e5eff5")],
      foreground=[("selected", "white")],
    )
    self.view = tk.StringVar(root, OVERVIEW)
    self.diagnostic = tk.BooleanVar(root)
    self.metrics, self.diagnostics = {}, {}
    self.score_run = None
    self.grade_status = ""
    self.ds = None
    self.export_excluded = set()
    self.state = {}
    self.cfg = {}
    self.token = None
    self.pending_archive = None
    body = ttk.Frame(root, padding=round(16 * self.scale))
    body.pack(fill="both", expand=True)
    head = ttk.Frame(body)
    head.pack(fill="x")
    self.settings = ttk.Button(head, text="批次设置", command=self.edit)
    self.settings.pack(side="right")
    ttk.Button(head, text="打开已有批次…", command=self.open).pack(side="right", padx=6)
    ttk.Button(head, text="新建任务…", command=self.new).pack(side="right")
    self.title = ttk.Label(
      head, text="Specialist 数据处理", font=(family, 16, "bold"), foreground="#173751"
    )
    self.title.pack(side="left", fill="x", expand=True)
    self.params = ttk.Label(
      body, text="打开已有批次，或新建任务并选择录制设备和保存方式。"
    )
    self.params.pack(fill="x", pady=(5, 10))
    bar = ttk.Frame(body)
    bar.pack(fill="x")
    self.buttons = {}
    for action, title in PHASES.items():
      button = ttk.Button(bar, text=title, command=lambda a=action: self.start(a))
      self.buttons[action] = button
    self.stop_button = ttk.Button(bar, text="停止", command=self.stop)
    self.status = ttk.Label(body, foreground="#334f64")
    self.status.pack(fill="x", pady=(10, 6))
    self.progress = ttk.Progressbar(body, mode="determinate")
    self.tools = tools = ttk.Frame(body)
    tools.pack(fill="x", pady=(4, 6))
    self.tabs = {}
    for name in (OVERVIEW, PAIRING, ACCURACY):
      self.tabs[name] = ttk.Radiobutton(
        tools,
        text=name,
        variable=self.view,
        value=name,
        style="View.Toolbutton",
        command=self.render_table,
      )
      self.tabs[name].pack(side="left", padx=(0, 3))
    self.issues = tk.BooleanVar()
    ttk.Checkbutton(
      tools, text="只看需处理", variable=self.issues, command=self.render_table
    ).pack(side="left", padx=10)
    self.include_rejected = ttk.Checkbutton(
      tools,
      text="超限诊断与汇总",
      variable=self.diagnostic,
      command=self.render_table,
    )
    files = ttk.Menubutton(tools, text="目录与报告")
    self.files_menu = tk.Menu(files, tearoff=False)
    self.files_menu.add_command(label="任务目录", command=lambda: open_path(self.ds))
    for title, key in [
      ("评分结果目录", "score"),
      ("预检报告 / 映射模板", "report"),
      ("训练数据目录", "training_export"),
      ("本次运行日志", "log"),
    ]:
      self.files_menu.add_command(label=title, command=lambda k=key: self.path(k))
    files.configure(menu=self.files_menu)
    files.pack(side="right")
    self.reference_button = ttk.Button(
      tools, text="参考锚点…", command=self.edit_reference
    )
    self.summary = tk.Frame(body, bg="#e3eef4")
    self.metrics_labels = []
    self.metrics_values = []
    for i, label in enumerate(
      ("独立验证通过", "RMSE / mm", "P50 / mm", "P90 / mm", "P99 / mm")
    ):
      self.summary.columnconfigure(i, weight=1, uniform="metrics")
      caption = tk.Label(
        self.summary, text=label, bg="#e3eef4", fg="#36546b", font=bold
      )
      caption.grid(row=0, column=i, pady=(6, 0))
      value = tk.Label(
        self.summary, bg="#e3eef4", fg="#123f5c", font=(family, 14 if i else 12, "bold")
      )
      value.grid(row=1, column=i, pady=(0, 5))
      self.metrics_labels.append(caption)
      self.metrics_values.append(value)
    self.grade_summary = ttk.Label(body, foreground="#204c67")
    self.area = area = ttk.Frame(body)
    area.columnconfigure(0, weight=1)
    area.rowconfigure(0, weight=1)
    self.table = ttk.Treeview(
      area,
      columns=[k for k, _, _ in COLS],
      show="headings",
      selectmode="extended",
      style="Trials.Treeview",
    )
    for k, title, width in COLS:
      width = round(width * self.scale)
      self.table.heading(k, text=title)
      self.table.column(
        k,
        width=width,
        minwidth=width,
        anchor="w" if k in ("camera", "vicon") else "center",
      )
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
      if horizontal:
        self.horizontal = scroll
        self.table.configure(xscrollcommand=self.scroll_columns)
      else:
        self.table.configure(yscrollcommand=scroll.set)
    self.table.tag_configure("stripe", background="#f1f6f9")
    self.table.tag_configure("issue", foreground="#9a4028")
    self.table.tag_configure("excluded", foreground="#69767c")
    self.table.bind("<<TreeviewSelect>>", lambda _: self.details())
    self.context_menu = tk.Menu(self.root, tearoff=False)
    self.table.bind("<Button-3>", self.trial_menu)
    foot = ttk.Frame(body)
    foot.pack(side="bottom", fill="x", pady=(4, 0))
    self.detail = ttk.Label(body, justify="left", foreground="#2b475b")
    self.detail.pack(side="bottom", fill="x", pady=4)
    body.bind(
      "<Configure>", lambda event: self.wrap_text(event.width - round(36 * self.scale))
    )
    area.pack(fill="both", expand=True, pady=(3, 2))
    self.viewer = ttk.Button(
      foot,
      text="查看重建",
      command=lambda: self.view_reconstruction(self.table.selection()[0]),
    )
    self.viewer.pack(side="left", padx=(0, 6))
    self.comparison = ttk.Button(foot, text="轨迹对比", command=self.view_comparison)
    self.trial_files = ttk.Menubutton(foot, text="试次文件")
    trial_menu = tk.Menu(self.trial_files, tearoff=False)
    for title, key in [
      ("试次原片", "raw"),
      ("轨迹目录", "estimate"),
      ("配对日志", "trial_log"),
      ("重建日志", "reconstruction_log"),
    ]:
      trial_menu.add_command(label=title, command=lambda k=key: self.path(k))
    self.trial_files.configure(menu=trial_menu)
    self.trial_files.pack(side="left")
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

  def scroll_columns(self, first, last):
    if float(first) == 0 and float(last) == 1:
      self.horizontal.grid_remove()
    else:
      self.horizontal.grid()
      self.horizontal.set(first, last)

  def wrap_text(self, width):
    for label in (self.params, self.status, self.detail, self.grade_summary):
      label.configure(wraplength=max(400, width))

  def select(self, ds):
    self.view.set(OVERVIEW)
    self.metrics, self.diagnostics = {}, {}
    self.diagnostic.set(False)
    self.score_run = None
    self.grade_status = ""
    self.issues.set(False)
    self.table.selection_remove(*self.table.selection())
    self.ds = ds.resolve(strict=True)
    self.token = None
    save_prefs(recent=str(self.ds))
    self.refresh()

  def new(self):
    DeviceDialog(self.root, self.new_task)

  def new_task(self, devices):
    if capture.joint(devices):
      LocalImport(self, DATASETS, devices=devices)
      return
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
      Settings(
        self, path, dict(jobs.DEFAULT, devices=devices, x3_only="vicon" not in devices)
      )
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

  def edit_reference(self):
    ref = simpledialog.askstring(
      "在线重建的世界坐标系",
      f"选择所有试次都能看到的锚点（{self.cfg['anchors']}）。\n变更后需重新运行整组 X3 重建，已有重建和母集会保留。",
      initialvalue=jobs.reference_anchor_id(self.cfg),
      parent=self.root,
    )
    if ref is None:
      return
    try:
      jobs.set_online_reference(self.ds, self.cfg, ref.strip())
      self.refresh()
    except (OSError, ValueError) as exc:
      messagebox.showerror("参考锚点", str(exc), parent=self.root)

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
        options, regenerate = selection
        jobs.launch(
          self.ds,
          action,
          regenerate=regenerate,
          expected_config=cfg,
          reconstruction_options=options,
        )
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
      run = s.get("score") if s.get("result") else None
      if run != self.score_run:
        self.score_run = run
        self.diagnostic.set(False)
        self.grade_status = ""
        self.metrics, self.diagnostics = {}, {}
        if run and (Path(run) / "diagnostics.csv").is_file():
          self.metrics, self.diagnostics = score_data(s)
        elif run:
          self.load_grades(run)
        if run:
          self.view.set(ACCURACY)
      self.settings.configure(text="追加在线批次…" if online else "批次设置")
      paired = not self.cfg.get("x3_only")
      if self.ds:
        mode = "X3 + Vicon" if paired else "仅 X3"
        if self.cfg.get("devices"):
          mode = capture.summary(self.cfg["devices"])
        boundary = (
          capture.AUDIO if self.cfg["boundary"] == "audio" else self.cfg["boundary"]
        )
        calibration = (
          f"   ·   标定 {self.cfg['calibration'] or '自动'}" if paired else ""
        )
        self.title.configure(text=self.ds.name)
        self.params.configure(
          text=(
            f"{mode}   ·   锚点 {self.cfg['anchors']}"
            f"   ·   世界参考锚点 {jobs.reference_anchor_id(self.cfg)}"
            f"   ·   边长 {self.cfg['size']} m   ·   {boundary}{calibration}"
          )
        )
      if online:
        self.reference_button.pack(side="right", padx=5)
        self.reference_button.configure(state="disabled" if active else "normal")
        source = "树莓派直传" if self.cfg.get("pi") else "本地在线"
        batch = self.cfg["batch"]
        if self.cfg.get("aligned_origin"):
          source += " · 请保留 data 和 review 原片"
        if self.cfg.get("local_realign"):
          source = "本地重对齐"
          count = len({row["batch"] for row in s.get("rows", [])})
          batch = f"{count} 个批次 · 请保留 data 和 review 原片"
        devices = self.cfg.get("devices")
        if devices:
          source = f"{capture.summary(devices)} · {source}"
        if capture.continuous(self.cfg):
          source += " · " + capture.CONTINUOUS
        self.params.configure(
          text=f"{source} · {self.cfg['date']} · {batch} · 锚点 {self.cfg['anchors']} · 世界参考锚点 {jobs.reference_anchor_id(self.cfg)} · 边长 {self.cfg['size']} m"
        )
      else:
        self.reference_button.pack_forget()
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
        available = {
          k: v and k in ("check", "archive", "reconstruct", "export_mother", "export")
          for k, v in available.items()
        }
        if capture.continuous(self.cfg):
          available["reconstruct"] = available["reconstruct"] and any(
            not row["excluded"] for row in s.get("rows", [])
          )
        available["score"] = bool(
          s.get("archived") and s.get("build") and jobs.has_online_vicon(self.cfg, s)
        )
      for k, b in self.buttons.items():
        b.pack_forget()
        if not online or k in (
          "check",
          "archive",
          "reconstruct",
          "score",
          "export_mother",
          "export",
        ):
          b.pack(side="right" if k == "all" else "left", padx=(0, 6))
        b.configure(
          state="normal" if self.ds and not active and available[k] else "disabled"
        )
      self.stop_button.configure(
        state="normal" if active and not stopping and s.get("job") else "disabled"
      )
      self.settings.configure(state="normal" if self.ds and not active else "disabled")
      if active:
        self.stop_button.pack(side="right", padx=5)
        self.progress.pack(before=self.tools, fill="x", pady=(0, 5))
      else:
        self.stop_button.pack_forget()
        self.progress.pack_forget()
      for i, enabled in enumerate(
        (
          self.ds,
          s.get("score"),
          s.get("report"),
          s.get("training_export"),
          s.get("job"),
        )
      ):
        self.files_menu.entryconfigure(i, state="normal" if enabled else "disabled")
      msg = s.get("message") or ("请先检查输入，或运行全流程。" if self.ds else "")
      if online and not s.get("message"):
        msg = "先检查并归档，再运行 X3 重建。右键试次可查看重建和触觉图像。"
      if stopping:
        msg = "正在停止当前任务及子进程…"
      elif active:
        msg = f"{s.get('phase', '启动')}  {s.get('current', '')}"
        if s.get("total"):
          unit = (
            " 条试次"
            if self.cfg.get("pi") and not s.get("phase", "").startswith("重建前")
            else ""
          )
          msg += f"    已完成 {s.get('done', 0)} / {s['total']}{unit}"
      elif s.get("status") == "running":
        msg = "上次任务已中断，可重新运行该阶段。"
      if s.get("status") == "failed":
        msg = "需处理 · " + msg
      if (
        s.get("action") == "score"
        and s.get("status") == "done"
        and s.get("result")
        and not active
      ):
        msg = score_summary(s)
      elif s.get("pairs"):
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

  def load_grades(self, run):
    """Read legacy trajectories outside the Tk process (system Python)."""
    output = tempfile.TemporaryFile(mode="w+")
    try:
      process = subprocess.Popen(
        [jobs.PYTHON, "-m", "scripts.process_workbench.vicon.report", run],
        cwd=jobs.ROOT,
        stdout=output,
      )
    except OSError:
      output.close()
      self.grade_status = "无法启动评级程序"
      return
    self.grade_status = "正在从旧版评分恢复训练等级…"

    def poll():
      if process.poll() is None:
        if self.score_run != run:
          process.terminate()
        self.root.after(250, poll)
        return
      with output:
        if self.score_run != run:
          return
        try:
          output.seek(0)
          rows = json.load(output)
          self.diagnostics = vicon_report.verified_rows(self.state, rows)
          self.grade_status = ""
        except (ValueError, OSError):
          self.grade_status = "读取旧版评分失败，请检查评分目录"
      self.render_table()

    self.root.after(250, poll)

  def render_table(self):
    selected = self.table.selection()
    focus = self.table.focus()
    self.table.delete(*self.table.get_children())
    s = self.state
    pairs = s.get("pairs", {})
    # Keep session offsets legible when opening a pre-onset batch.
    online = self.cfg.get("online")
    audio = (
      not online
      and self.cfg.get("boundary") == "audio"
      and (not pairs or any("audio_offset_s" in p for p in pairs.values()))
    )
    self.table.heading("offset", text="起音偏移 / s" if audio else "会话偏移 / s")
    available = {
      OVERVIEW: True,
      PAIRING: bool(pairs) or (self.ds and not online and not self.cfg.get("x3_only")),
      ACCURACY: bool(s.get("result")),
    }
    for name, button in self.tabs.items():
      button.configure(state="normal" if available[name] else "disabled")
    if not available[self.view.get()]:
      self.view.set(OVERVIEW)
    view = self.view.get()
    diagnostic = view == ACCURACY and self.diagnostic.get()
    self.table.heading("camera", text="原批次 / 片段" if online else "X3 主镜头")
    self.table.heading("frames", text="X3 帧数")
    self.table.column("vicon", minwidth=round((335 if online else 155) * self.scale))
    if view == ACCURACY:
      self.comparison.pack(before=self.trial_files, side="left", padx=(0, 6))
    else:
      self.comparison.pack_forget()
    if view == ACCURACY:
      columns = (
        "n",
        "role",
        "grade",
        "status",
        *(("start_delta", "corr") if online else ()),
        "evaluated",
        *(("scale", "rmse") if self.diagnostics else ()),
        "p50",
        "p90",
        "p99",
      )
    elif view == PAIRING:
      columns = (
        "n",
        "pair",
        "signal",
        *(("start_delta",) if online else ()),
        "offset",
        "corr",
        "vicon",
      )
    elif online:
      columns = (
        "n",
        "camera",
        "frames",
        "archive",
        "build",
        "state",
        "export_excluded",
      )
    else:
      columns = (
        "n",
        "camera",
        "vicon",
        "excluded",
        "export_excluded",
        "archive",
        "build",
        "state",
      )
    if tuple(self.table["displaycolumns"]) != columns:
      self.table.configure(displaycolumns=columns)
      for k, _, _ in COLS:
        if k in columns:
          self.table.column(k, width=self.table.column(k, "minwidth"))
      self.table.xview_moveto(0)
    if view == ACCURACY and self.metrics:
      group = "all_holdouts" if diagnostic else "passed_holdouts"
      self.metrics_labels[0].configure(
        text="全部可评估（诊断）" if diagnostic else "独立验证通过"
      )
      summary = self.metrics.get(group, ["暂无统计", "—", "—", "—", "—"])
      for label, value in zip(self.metrics_values, summary, strict=True):
        label.configure(text=value)
      self.summary.pack(before=self.area, fill="x", pady=(1, 6))
      if "all_holdouts" in self.metrics and any(
        r["status"] == "scale_rejected" for r in self.diagnostics.values()
      ):
        self.include_rejected.pack(side="left", padx=5)
      else:
        self.include_rejected.pack_forget()
    else:
      self.summary.pack_forget()
      self.include_rejected.pack_forget()
    if view == ACCURACY:
      counts = Counter(
        vicon_quality.grade(self.diagnostics.get(row["trial"], {}))
        for row in s.get("rows", [])
      )
      totals = "   ·   ".join(
        f"{label} {counts[k]}" for k, label in vicon_quality.LABELS.items()
      )
      self.grade_summary.configure(
        text=self.grade_status
        or (
          f"全批（含标定）   {totals}   ·   未评级 {counts[None]}       "
          "高精度 ±5% 且 P90 ≤ 15 mm    可用 ±10% 且 P90 ≤ 20 mm"
        )
      )
      self.grade_summary.pack(before=self.area, fill="x", pady=(0, 6))
    else:
      self.grade_summary.pack_forget()
    visible = 0
    for row in s.get("rows", []):
      n = row["trial"]
      pair = pairs.get(n, {})
      result = s.get("result", {}).get(n, {})
      build = s.get("build_rows", {}).get(n, {})
      diag = self.diagnostics.get(n, {})
      level = vicon_quality.grade(diag)
      problem = (
        row.get("issue")
        or (build and not build.get("state_rrd"))
        or pair.get("status") not in (None, "pass")
        or (view == ACCURACY and level == "review")
        or result.get("status") not in (None, "pass")
      )
      if self.issues.get() and not problem:
        continue
      status = result.get("status")
      if build.get("reconstruction") == "reconstruction_error":
        status = "reconstruction_error"
      values = dict(
        n=n,
        camera=row["x3_front"],
        vicon=pair.get("vicon_file") or row["recording"] or "—",
        excluded="是" if row["excluded"] else "—",
        export_excluded="读取失败"
        if self.export_excluded is None
        else "是"
        if n in self.export_excluded
        else "—",
        archive=("已关联" if self.cfg.get("local_realign") else "已归档")
        if row.get("archived")
        else ("待核对" if row.get("issue") else "—"),
        build=show(build.get("reconstruction")),
        state=show(build.get("state_status")),
        pair=show(pair.get("status")),
        signal=show(pair.get("signal")),
        start_delta=online_start_delta(pair, build) if online else "—",
        offset=offset_display(pair, audio),
        corr=show(pair.get("corr")),
        role=show(result.get("stage")),
        frames=row.get("frames", "—"),
        evaluated=diag.get("frames") or show(result.get("full_frames")),
        status=show(status),
        grade=vicon_quality.LABELS.get(
          level, "计算中" if self.grade_status.startswith("正在") else "未评级"
        ),
        scale=f"{float(diag['scale']):.4f}" if diag else "—",
      )
      for key in ERROR_KEYS:
        # P90 explains the grade even when strict-only statistics are active.
        use_diag = diag and (
          status == "pass"
          or (
            status == "scale_rejected"
            and (diagnostic or not self.metrics or key == "p90_mm")
          )
        )
        value = diag.get(key) if use_diag else result.get("full_" + key)
        try:
          values[key[:-3]] = f"{float(value):.2f}"
        except (TypeError, ValueError):
          values[key[:-3]] = "—"
      tags = ["stripe"] if visible % 2 else []
      highlighted = problem
      if view == ACCURACY and level == "usable" and status == "scale_rejected":
        highlighted = row.get("issue") or pair.get("status") not in (None, "pass")
      if not self.issues.get() and view != ACCURACY:
        highlighted = (
          row.get("issue") or (build and not build.get("state_rrd"))
          if view == OVERVIEW
          else pair.get("status") not in (None, "pass")
        )
      if highlighted or row["excluded"]:
        tags.append("issue" if highlighted else "excluded")
      self.table.insert(
        "", "end", iid=n, values=[values[k] for k, _, _ in COLS], tags=tags
      )
      visible += 1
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
      if len(selected) == 1
      and (
        not self.cfg.get("online")
        or self.state.get("build_rows", {}).get(selected[0], {}).get("estimate")
      )
      else "disabled",
      command=lambda: self.view_reconstruction(selected[0]),
    )
    if self.view.get() == ACCURACY:
      menu.add_command(
        label="轨迹对比",
        state="normal" if self.can_compare(selected) else "disabled",
        command=self.view_comparison,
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

  def can_compare(self, ids):
    return bool(
      len(ids) == 1
      and self.state.get("score")
      and self.state.get("result", {}).get(ids[0], {}).get("status")
      in ("pass", "scale_rejected")
    )

  def view_comparison(self):
    ids = self.table.selection()
    if not self.can_compare(ids):
      return
    self.launch_viewer(
      "轨迹对比",
      ids[0],
      [
        jobs.PYTHON,
        jobs.WORKBENCH / "view_vicon.py",
        self.state["score"],
        ids[0],
      ],
    )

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
    self.launch_viewer("查看重建", trial, command)

  def launch_viewer(self, title, trial, command):
    log = tempfile.TemporaryFile(mode="w+", errors="replace")
    try:
      viewer = subprocess.Popen(command, stdout=log, stderr=log, start_new_session=True)
    except OSError as exc:
      log.close()
      messagebox.showerror(title, str(exc), parent=self.root)
      return

    def check():
      if viewer.poll() is None:
        self.root.after(750, check)
        return
      try:
        if viewer.returncode:
          log.seek(0)
          messagebox.showerror(
            f"{title} · {trial}", log.read()[-1500:], parent=self.root
          )
      finally:
        log.close()

    check()

  def details(self):
    ids = self.table.selection()
    can_view = len(ids) == 1 and (
      not self.cfg.get("online")
      or self.state.get("build_rows", {}).get(ids[0], {}).get("estimate")
    )
    self.viewer.configure(state="normal" if can_view else "disabled")
    self.comparison.configure(state="normal" if self.can_compare(ids) else "disabled")
    self.trial_files.configure(state="normal" if len(ids) == 1 else "disabled")
    if not ids:
      hint = "选择一条试次查看详情，右键可标记数据集排除。"
      if self.view.get() == ACCURACY and self.metrics:
        hint = "统计按评估帧汇总，不含标定试次。" + (
          "诊断包含尺度超限的试次。"
          if self.diagnostic.get()
          else "超限试次默认显示尺度和 P90，勾选「超限诊断与汇总」查看其余指标。"
        )
      if self.issues.get() and self.view.get() == ACCURACY and self.metrics:
        hint = "仅筛选下方试次表。上方统计仍按整批汇总，不含标定试次。"
      if self.cfg.get("online") and self.view.get() in (PAIRING, ACCURACY):
        hint += " 起始差以 X3 状态轨迹首帧为准，正值表示 Vicon 先开始，负值表示 Vicon 后开始。"
      self.detail.configure(text=hint)
      return
    if len(ids) > 1:
      self.detail.configure(text=f"已选中 {len(ids)} 条试次")
      return
    n = ids[0]
    row = next((r for r in self.state.get("rows", []) if r["trial"] == n), {})
    result = self.state.get("result", {}).get(n, {})
    pair = self.state.get("pairs", {}).get(n, {})
    offset = offset_detail(pair)
    if (
      self.state.get("build_rows", {}).get(n, {}).get("reconstruction")
      == "reconstruction_error"
    ):
      self.detail.configure(
        text=f"{n}    重建失败    ·    请从「试次文件」打开重建日志。"
      )
      return
    if self.cfg.get("online") and pair:
      offset = f"   ·   {pair['reason']}" if pair.get("reason") else ""
      delta = self.table.set(n, "start_delta")
      if delta != "—":
        offset += f"   ·   起始差 {delta} ms（X3 状态首帧 − Vicon 首帧）"
      if pair.get("correction_ms") not in (None, ""):
        offset += f"   ·   速度校正 {float(pair['correction_ms']):+.1f} ms"
      if result.get("rejected_scale"):
        scale = self.table.set(n, "scale")
        if scale == "—":
          scale = result["rejected_scale"]
        offset += f"   ·   拟合尺度 {scale}，超出 0.95–1.05"
    if self.view.get() == ACCURACY:
      offset = f"   ·   训练等级 {self.table.set(n, 'grade')}" + offset
      if not self.can_compare(ids):
        offset += "   ·   缺少有效配对或评分结果，无法对比轨迹"
      elif result["status"] == "scale_rejected":
        offset += "   ·   轨迹对比保留原始尺度差异"
      else:
        offset += "   ·   在轨迹对比中右键点击曲线可定位视频"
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
    self.log.pack(side="bottom", before=self.area, fill="x", pady=(5, 0))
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

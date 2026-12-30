"""Configure observation and action fields for a batch training export."""

import json
import subprocess
import tempfile
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk
from tkinter.scrolledtext import ScrolledText

from scripts.process_workbench.core import jobs
from scripts.process_workbench.training import recipe as recipe_yaml
from scripts.process_workbench.training.settings import (
  ACTIONS,
  DEFAULT_HISTORY_STEPS,
  PRESETS,
  STATES,
  TRAINING_FPS,
  VIRTUAL,
  batch_rows,
  builtin_recipe,
  dataset_name,
  mother_recipe,
  mother_versions,
  preset_defaults,
  save_preset_defaults,
  size_notice,
  validate,
  vicon_passed,
)
from scripts.process_workbench.vicon import quality as vicon_quality
from scripts.process_workbench.vision.image_config import (
  CURRENT,
  ONLINE,
  VIDEO_HZ,
  image_format,
)


class CornerDialog(simpledialog.Dialog):
  """Only the explicit accept button can approve the current crop."""

  def __init__(self, parent, warning):
    self.warning = warning
    super().__init__(parent, "确认鱼眼黑角")

  def body(self, master):
    ttk.Label(master, text=self.warning, wraplength=440, justify="left").pack(
      padx=12, pady=10
    )
    ttk.Label(master, text="接受后将保留当前视野，黑角会出现在训练视频中。").pack(
      padx=12, pady=4
    )

  def buttonbox(self):
    bar = ttk.Frame(self)
    bar.pack(pady=10)
    ttk.Button(bar, text="接受黑角", command=self.ok).pack(side="left", padx=6)
    ttk.Button(bar, text="更换 HFOV", command=self.change).pack(side="left", padx=6)
    ttk.Button(bar, text="取消导出", command=self.cancel).pack(side="left", padx=6)
    self.bind("<Escape>", self.cancel)

  def apply(self):
    self.result = "accept"

  def change(self):
    self.result = "edit"
    self.cancel()


class ExportDialog(tk.Toplevel):
  def __init__(self, app, *, mother=False):
    if mother:
      kept, skipped = batch_rows(app.ds, app.state)
    else:
      versions = mother_versions(app.ds)
      if not versions:
        raise ValueError("请先导出母集")
    super().__init__(app.root)
    self.app = app
    self.ds = app.ds
    self.cfg = app.cfg.copy()
    self.mother = mother
    self.title("导出母集" if mother else "导出训练数据")
    self.transient(app.root)
    self.grab_set()
    self.resizable(True, True)
    self.pending = []
    self.scan = None
    self.after_id = None
    self.protocol("WM_DELETE_WINDOW", self.close)
    panel = ttk.Frame(self, padding=12)
    panel.pack(fill="both", expand=True)
    panel.columnconfigure(1, weight=1)
    self.vars = {}
    self.inputs = {}

    def field(row, key, label, value, choices=(), browse=None):
      var = tk.StringVar(value=value)
      self.vars[key] = var
      ttk.Label(panel, text=label).grid(row=row, column=0, sticky="w", pady=2)
      w = (
        ttk.Combobox(panel, textvariable=var, values=choices, state="readonly")
        if choices
        else ttk.Entry(panel, textvariable=var)
      )
      w.grid(row=row, column=1, sticky="ew", pady=2)
      if browse:
        pick = ttk.Button(panel, text="选择…", command=lambda: self.choose(key, browse))
        pick.grid(row=row, column=2)
        self.inputs[key] = (w, pick)
      return w

    row = 6 if mother else 14
    self.vicon_filter = tk.StringVar(value=vicon_quality.FILTERS["all"])
    ttk.Label(panel, text="Vicon 训练等级").grid(row=row, column=0, sticky="w")
    grade_picker = ttk.Combobox(
      panel,
      textvariable=self.vicon_filter,
      state="readonly",
      values=list(vicon_quality.FILTERS.values()),
    )
    grade_picker.grid(row=row, column=1, sticky="ew", pady=3)
    if not mother:
      grade_picker.bind("<<ComboboxSelected>>", lambda _: self.report_text(""))
    if mother:
      ttk.Label(
        panel,
        text=f"{self.ds.name}   ·   当前批次 {len(kept)} 条可用 state，{len(skipped)} 条排除或缺失",
      ).grid(row=0, column=0, columnspan=3, sticky="w")
      field(1, "task", "任务名", self.ds.name)
      field(
        2,
        "prompt",
        "任务指令",
        "pick up the object and drop it"
        if self.ds.name.startswith("pick_and_drop")
        else self.ds.name,
      )
      field(3, "percent", "验证试次比例（%）", "10")
      field(4, "split", "复用划分（可选）", "", browse="file")
      self.vicon_only = tk.BooleanVar(value=False)
      ready = app.state.get("pair_ready") and not self.cfg.get("x3_only")
      if ready:
        passed = sum(vicon_passed(app.state, n) for n in kept)
        hint = f"勾选后额外排除 {len(kept) - passed} 条，保留 {passed} 条。只看时间配对结果。"
      else:
        hint = (
          "仅 X3 批次无配对结果。"
          if self.cfg.get("x3_only")
          else "完成本批时间配对后可启用。"
        )
      ttk.Checkbutton(
        panel,
        text="额外屏蔽未通过 Vicon 时间配对的试次",
        variable=self.vicon_only,
        state="normal" if ready else "disabled",
      ).grid(row=5, column=0, columnspan=3, sticky="w", pady=(8, 0))
      ttk.Label(
        panel,
        text=(
          f"在线母集保存 {ONLINE.label} 视频、TCP、原帧号、双路触觉和编码器原始数据。\n"
          if self.cfg.get("online")
          else hint
          + f"\n母集保存 {CURRENT.label}、{VIDEO_HZ} Hz 视频和逐帧 TCP。缺少高清 state 时自动补生成。\n"
        )
        + "保存到 single/training/meta/，目录已存在时自动添加版本号。",
      ).grid(row=7, column=0, columnspan=3, sticky="w", pady=8)
      bar = ttk.Frame(panel)
      bar.grid(row=8, column=0, columnspan=3, sticky="e")
      ttk.Button(bar, text="开始导出", command=self.start).pack(side="left", padx=5)
      ttk.Button(bar, text="取消", command=self.close).pack(side="left")
      return

    self.source = field(0, "source", "来源母集", versions[0], versions)
    self.source.bind("<<ComboboxSelected>>", lambda _: self.show_source())
    self.summary = ttk.Label(panel, wraplength=565)
    self.summary.grid(row=10, column=0, columnspan=3, sticky="w", pady=4)
    preset = field(
      1,
      "preset",
      "输出预设",
      "DECO · 逐帧 TCP" if self.cfg.get("online") else "openpi · 末端相对 H16",
      [
        p
        for p, config in PRESETS.items()
        if p != "自定义窗口" and (not self.cfg.get("online") or config[0] == "frames")
      ],
    )
    preset.bind("<<ComboboxSelected>>", lambda _: self.apply_preset())
    ttk.Button(panel, text="更新当前预设默认值", command=self.save_defaults).grid(
      row=1, column=2, padx=(5, 0)
    )
    self.use_state = tk.BooleanVar(value=True)
    self.state_toggle = ttk.Checkbutton(
      panel, text="包含数值 state", variable=self.use_state, command=self.toggle
    )
    self.state_toggle.grid(row=3, column=0, sticky="w")
    fields = ttk.Frame(panel)
    fields.grid(row=3, column=1, columnspan=2, sticky="w")
    self.fields = {}
    self.checks = []
    for i, (key, label) in enumerate(STATES.items()):
      var = tk.BooleanVar()
      self.fields[key] = var
      widget = ttk.Checkbutton(fields, text=label, variable=var, command=self.toggle)
      widget.grid(row=i // 2, column=i % 2, sticky="w")
      self.checks.append(widget)
    ttk.Label(panel, text="观测历史步数（含当前帧）").grid(row=4, column=0, sticky="w")
    history = ttk.Frame(panel)
    history.grid(row=4, column=1, columnspan=2, sticky="w", pady=2)
    self.vars["history_steps"] = tk.StringVar(value=str(DEFAULT_HISTORY_STEPS))
    ttk.Spinbox(
      history, from_=1, to=2147483647, width=6, textvariable=self.vars["history_steps"]
    ).pack(side="left")
    ttk.Label(history, text="  1 只看 t，2 看 t−1 和 t，RGB 与 state 同步").pack(
      side="left"
    )
    self.action = field(5, "action", "动作含义", "", list(ACTIONS.values()))
    self.action.bind("<<ComboboxSelected>>", lambda _: self.toggle())
    field(6, "horizon", "动作 chunk size（步）", "16")
    field(7, "calibration", "FR3 标定 JSON", "", browse="file")
    field(8, "measured", "实测关节 NPZ 目录", "", browse="folder")
    self.hint = ttk.Label(panel, wraplength=570)
    self.hint.grid(row=9, column=0, columnspan=3, sticky="w")
    self.fps = field(11, "fps", "训练采样频率（Hz）", str(VIDEO_HZ), TRAINING_FPS)
    controls = ttk.Frame(panel)
    controls.grid(row=12, column=0, columnspan=3, sticky="w", pady=3)
    self.image_widgets = []
    for key, label in (
      ("fov_deg", "HFOV °"),
      ("offset_x", "X 比例"),
      ("offset_y", "Y 比例"),
      ("width", "输出宽"),
      ("height", "高"),
    ):
      ttk.Label(controls, text=label).pack(side="left", padx=3)
      self.vars[key] = tk.StringVar()
      widget = ttk.Entry(controls, width=7, textvariable=self.vars[key])
      widget.pack(side="left")
      if key == "fov_deg":
        self.fov_entry = widget
      self.image_widgets.append(widget)
    files = ttk.Frame(panel)
    files.grid(row=13, column=0, columnspan=3, sticky="w")
    self.load_button = ttk.Button(files, text="加载 YAML…", command=self.load_yaml)
    self.load_button.pack(side="left")
    self.save_button = ttk.Button(files, text="另存 YAML…", command=self.save_yaml)
    self.save_button.pack(side="left", padx=4)
    self.image_note = ttk.Label(files)
    self.image_note.pack(side="left")
    self.queue = ttk.Label(panel, wraplength=550)
    self.queue.grid(row=15, column=0, columnspan=3, sticky="w")
    self.report = ScrolledText(panel, width=65, height=4, wrap="word", state="disabled")
    self.report.grid(row=16, column=0, columnspan=3, sticky="ew", pady=4)
    bar = ttk.Frame(panel)
    bar.grid(row=17, column=0, columnspan=3, sticky="ew")
    for title, callback in [
      ("添加到组合", self.add),
      ("清空组合", self.clear),
      ("预览", self.preview),
      ("开始导出", self.start),
      ("取消", self.close),
    ]:
      ttk.Button(bar, text=title, command=callback).pack(side="left", padx=2)
    self.size_hint = ttk.Label(panel)
    self.size_hint.grid(row=2, column=0, columnspan=3, sticky="w")
    for key in ("width", "height", "preset"):
      self.vars[key].trace_add("write", self.update_size_hint)
    self.show_source()
    self.apply_preset()

  def update_size_hint(self, *_):
    self.size_hint.configure(text="")
    if not getattr(self, "calibrated", False):
      return
    try:
      size = {key: int(self.vars[key].get()) for key in ("width", "height")}
    except ValueError:
      return
    preset = self.vars["preset"].get()
    notice = size_notice(dict(size, preset=preset))
    model = "DECO" if preset.startswith("DECO") else "OpenPI"
    self.size_hint.configure(text=notice or f"{model} 输入尺寸与导出视频一致。")

  def show_source(self):
    self.report_text("")
    previous = getattr(self, "calibrated", None)
    self.source_format = None
    config = self.ds / "single/training" / self.vars["source"].get() / "config"
    try:
      info = json.loads((config / "info.json").read_text())
      self.source_format = image_format(info)
      self.calibrated = "camera_profiles" in info
      for widget in [*self.image_widgets, self.load_button, self.save_button]:
        widget.configure(state="normal" if self.calibrated else "disabled")
      self.image_note.configure(
        text="光心偏移，向右、向下为正"
        if self.calibrated
        else "旧母集无标定，仅支持原图导出"
      )
      scope = {True: "仅配对通过", False: "未额外筛选配对"}.get(
        info.get("vicon_only"), "旧版母集"
      )
      key = info.get("mother_vicon_filter", "all")
      if key != "all":
        scope += " · 母集已选" + vicon_quality.FILTERS[key]
      text = (
        f"{info['task_name']} · {scope} · {info['total_episodes']} 段 · {info['total_frames']} 帧\n"
        f"沿用母集划分和 {self.source_format.label} 视频。任务指令  {info['prompt']}"
      )
    except (ValueError, OSError, KeyError, TypeError):
      text = "请检查母集配置或切换母集版本。"
    self.summary.configure(text=text)
    self.update_size_hint()
    if (
      self.pending and self.source_format and not self.calibrated and previous is False
    ):
      for recipe in self.pending:
        recipe.update(width=self.source_format.size, height=self.source_format.size)
      self.queue.configure(
        text="导出组合：" + "、".join(map(dataset_name, self.pending))
      )
    elif self.pending and previous != self.calibrated:
      self.clear()
      self.report_text("来源已切换，请重新添加组合。")

  def choose(self, key, kind):
    picker = filedialog.askdirectory if kind == "folder" else filedialog.askopenfilename
    path = picker(parent=self)
    if path:
      self.vars[key].set(path)

  def apply_preset(self):
    name = self.vars["preset"].get()
    try:
      recipe = preset_defaults(name)
    except (OSError, ValueError) as exc:
      recipe = builtin_recipe(name)
      self.report_text(f"无法读取已保存的默认值，已载入内置参数：{exc}")
    self.apply_recipe(recipe)

  def load_yaml(self):
    path = filedialog.askopenfilename(parent=self, filetypes=[("YAML", "*.yaml *.yml")])
    if path:
      try:
        self.apply_recipe(recipe_yaml.load(Path(path), validate=False))
        self.report_text(f"已加载 {path}，当前修改会随训练集另存。")
      except (ValueError, OSError, KeyError) as exc:
        messagebox.showerror("配置无效", str(exc), parent=self)

  def save_yaml(self):
    try:
      recipe = self.recipe()
      recipe_yaml.settings.validate_recipe(recipe)
      path = filedialog.asksaveasfilename(parent=self, defaultextension=".yaml")
      if path:
        recipe_yaml.save(Path(path), recipe)
    except (OSError, ValueError) as exc:
      messagebox.showerror("保存配置", str(exc), parent=self)

  def apply_recipe(self, recipe):
    name = recipe["preset"]
    self.vars["preset"].set(name)
    self.state_order = recipe["states"].copy()
    mode = PRESETS[name][0]
    self.use_state.set(bool(recipe["states"]))
    for k, v in self.fields.items():
      v.set(k in recipe["states"])
    self.vars["action"].set(ACTIONS[recipe["action"]])
    for key in (
      "fov_deg",
      "offset_x",
      "offset_y",
      "width",
      "height",
      "history_steps",
      "horizon",
      "fps",
      "calibration",
      "measured",
    ):
      self.vars[key].set(str(recipe[key]))
    self.fps.configure(state="disabled" if mode == "frames" else "readonly")
    self.action.configure(state="disabled" if mode == "frames" else "readonly")
    self.state_toggle.configure(state="disabled" if mode == "frames" else "normal")
    self.toggle()

  def save_defaults(self):
    try:
      recipe = self.recipe()
      save_preset_defaults(recipe)
    except (ValueError, OSError) as exc:
      messagebox.showerror("更新预设默认值", str(exc), parent=self)
      return
    self.report_text(
      f"已更新「{recipe['preset']}」的默认值。下次选择此预设时会自动载入。"
    )

  def toggle(self):
    fixed = PRESETS[self.vars["preset"].get()][0] == "frames"
    for w in self.checks:
      w.configure(state="normal" if self.use_state.get() and not fixed else "disabled")
    joints = (
      self.fields["joint_position"].get() and self.use_state.get()
    ) or self.vars["action"].get() in (
      ACTIONS["joint_absolute"],
      ACTIONS["joint_velocity"],
    )
    base = self.vars["action"].get() == ACTIONS["base_delta"]
    for key, enabled in (("calibration", joints or base), ("measured", joints)):
      for widget in self.inputs[key]:
        widget.configure(state="normal" if enabled else "disabled")
    if joints and not self.vars["calibration"].get() and not base:
      self.vars["calibration"].set(str(VIRTUAL))
    hint = "动作从 t+1 开始，每个动作的最后一维为目标夹爪开度。"
    if fixed:
      hint = "逐帧保存绝对 TCP，训练时构造窗口。"
    elif base:
      hint = "基座系增量需要现场的 base_from_world_xyz_xyzw 标定。"
    elif joints:
      hint = "实测目录留空时使用连续 IK。内置 first_tcp 配置按首帧虚拟放置，现场基座请选实测标定。"
    self.hint.configure(text=hint)

  def recipe(self):
    if not self.source_format:
      raise ValueError("请先选择有效的母集")
    v = {k: x.get().strip() for k, x in self.vars.items()}
    default_states = self.state_order
    order = list(dict.fromkeys([*default_states, *STATES]))
    states = [k for k in order if self.use_state.get() and self.fields[k].get()]
    if self.use_state.get() and not states:
      raise ValueError("请选择 state 字段，或取消「包含数值 state」")
    if not v["history_steps"].isdecimal() or int(v["history_steps"]) < 1:
      raise ValueError("观测历史步数须为正整数，最小为 1（仅当前帧）")
    return dict(
      preset=v["preset"],
      width=int(v["width"]) if self.calibrated else self.source_format.size,
      height=int(v["height"]) if self.calibrated else self.source_format.size,
      fov_deg=float(v["fov_deg"]),
      offset_x=float(v["offset_x"]),
      offset_y=float(v["offset_y"]),
      fps=int(v["fps"]),
      states=states,
      history_steps=int(v["history_steps"]),
      horizon=int(v["horizon"]),
      action=next(k for k, s in ACTIONS.items() if s == v["action"]),
      measured=v["measured"]
      if self.inputs["measured"][0].instate(["!disabled"])
      else "",
      calibration=v["calibration"]
      if self.inputs["calibration"][0].instate(["!disabled"])
      else "",
    )

  def options(self):
    if self.mother:
      options = dict(
        mother=True,
        vicon_only=self.vicon_only.get(),
        task=self.vars["task"].get().strip(),
        prompt=self.vars["prompt"].get().strip(),
        validation_percent=float(self.vars["percent"].get()),
        split_file=self.vars["split"].get().strip(),
        online=bool(self.cfg.get("online")),
        recipes=[mother_recipe(self.cfg.get("online"))],
      )
    else:
      recipe = self.recipe()
      recipes = self.pending.copy()
      if recipe not in recipes:
        recipes.append(recipe)
      options = dict(
        source=self.vars["source"].get(), recipes=recipes, require_fov=self.calibrated
      )
    if self.cfg.get("online") and any(
      PRESETS[r["preset"]][0] != "frames" for r in options["recipes"]
    ):
      raise ValueError("在线母集仅支持 DECO · 逐帧 TCP")
    options["vicon_filter"] = next(
      k
      for k, label in vicon_quality.FILTERS.items()
      if label == self.vicon_filter.get()
    )
    validate(options)
    return options

  def add(self):
    try:
      recipe = self.options()["recipes"]
      self.pending = recipe
      self.queue.configure(
        text="导出组合（含当前配置）：" + "、".join(dataset_name(r) for r in recipe)
      )
    except (ValueError, OSError) as exc:
      messagebox.showerror("导出设置", str(exc), parent=self)

  def clear(self):
    self.pending.clear()
    self.queue.configure(text="仅导出当前配置")

  def report_text(self, value):
    self.report.configure(state="normal")
    self.report.delete("1.0", "end")
    self.report.insert("1.0", value)
    self.report.configure(state="disabled")

  def preview(self, *, launch=False):
    if self.scan:
      return
    try:
      options = self.options()
      self.preview_options = options
      self.launch_options = options if launch else None
      with tempfile.TemporaryFile("w+") as spec:
        json.dump(options, spec)
        spec.seek(0)
        self.output = tempfile.TemporaryFile("w+")
        self.scan = subprocess.Popen(
          [jobs.PYTHON, jobs.WORKBENCH / "workbench_training.py", self.ds],
          stdin=spec,
          stdout=self.output,
          stderr=self.output,
        )
    except (ValueError, OSError) as exc:
      messagebox.showerror("预览", str(exc), parent=self)
      return
    self.source.configure(state="disabled")
    self.report_text("正在读取母集分段和划分…")
    self.poll()

  def poll(self):
    self.after_id = None
    if self.scan.poll() is None:
      self.after_id = self.after(150, self.poll)
      return
    self.output.seek(0)
    text = self.output.read()
    code = self.scan.returncode
    self.output.close()
    self.scan = None
    self.source.configure(state="readonly")
    try:
      if code:
        raise ValueError(text[-1200:])
      data = json.loads(text.strip().splitlines()[-1] if text.strip() else "")
      warnings = data["corner_warnings"]
      if self.preview_options != self.options():
        self.report_text("设置已更改，请重新预览或开始导出。")
        return
      if self.launch_options is not None:
        opts = self.launch_options
        self.launch_options = None
        if self.confirm_corners(opts, warnings):
          self.launch_export(opts)
        return
      lines = [f"配置 {int(i) + 1} · {warning}" for i, warning in warnings.items()]
      lines.append(f"筛选后 {data['eligible']} 条试次 · 输出目录 {data['directory']}")
      for i, c in enumerate(data["counts"], 1):
        lines.append(
          f"{data['names'][i - 1] if len(data['names']) > 1 else '样本'}：观测 {c['history_steps']} 步，训练 {c['train']} 条 / 验证 {c['val']} 条，{c['frames']} 帧，{c['windows']} 个窗口"
        )
        if c["no_windows"]:
          lines.append("  连续曝光不足以构造该长度的窗口：" + " ".join(c["no_windows"]))
      if data["skipped"]:
        groups = {}
        for n, reason in data["skipped"].items():
          groups.setdefault(reason, []).append(n)
        lines += [f"{r}：{' '.join(ns)}" for r, ns in groups.items()]
      self.report_text(
        "\n".join(lines) + "\n预览按母集分段计算，关节标签在导出时校验。"
      )
    except (ValueError, OSError) as exc:
      self.report_text(f"导出前检查失败：{exc}")

  def confirm_corners(self, opts, warnings):
    recipes = opts["recipes"]
    for key, warning in warnings.items():
      i = int(key)
      message = f"配置 {i + 1} · {recipes[i]['preset']}\n{warning}"
      choice = CornerDialog(self, message).result
      self.grab_set()
      if choice == "edit":
        # Keep the other batch entries, and put the affected one in the editor.
        self.pending = recipes[:i] + recipes[i + 1 :]
        self.apply_recipe(recipes[i])
        self.queue.configure(
          text="已保留的配置：" + "、".join(map(dataset_name, self.pending))
          if self.pending
          else "仅导出当前配置"
        )
        self.report_text(warning + "\n修改 HFOV 后请重新开始导出。")
        self.fov_entry.focus_set()
        self.fov_entry.selection_range(0, "end")
        return False
      if choice != "accept":
        self.report_text("已取消导出，未写入训练集。")
        return False
    # Never carry approval back into the editable queue or a future export.
    opts["recipes"] = [
      dict(r, allow_black_corners=True) if str(i) in warnings else r
      for i, r in enumerate(recipes)
    ]
    return True

  def launch_export(self, opts):
    jobs.launch(self.ds, "export", export_options=opts, expected_config=self.cfg)
    self.close()
    self.app.refresh()

  def start(self):
    if not self.mother and self.calibrated:
      self.preview(launch=True)
      return
    try:
      self.launch_export(self.options())
    except (ValueError, OSError) as exc:
      messagebox.showerror(self.title(), str(exc), parent=self)

  def close(self):
    if self.after_id is not None:
      self.after_cancel(self.after_id)
    if self.scan:
      if self.scan.poll() is None:
        self.scan.terminate()
      self.scan.wait()
      self.output.close()
    self.destroy()

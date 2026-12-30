"""First step of a new Specialist task. No filesystem or network operations here."""

import tkinter as tk
from tkinter import ttk

from ..core import devices as capture


class DeviceDialog(tk.Toplevel):
  def __init__(self, parent, proceed):
    super().__init__(parent)
    self.proceed = proceed
    self.title("新建任务 · 录制设备")
    self.transient(parent)
    self.resizable(False, False)
    self.bind("<Escape>", lambda _: self.destroy())
    self.bind("<Return>", lambda _: self.next.invoke())
    body = ttk.Frame(self, padding=(22, 18))
    body.pack(fill="both", expand=True)
    ttk.Label(body, text="选择参与录制的设备", font=("TkDefaultFont", 14, "bold")).pack(
      anchor="w"
    )
    ttk.Label(body, text="勾选本次使用的设备，并选择 X3 的保存方式。").pack(
      anchor="w", pady=(4, 16)
    )
    grid = ttk.Frame(body)
    grid.pack(fill="x")
    self.active, self.storage, self.controls = {}, {}, {}
    for row, (key, label) in enumerate(capture.DEVICES.items()):
      self.active[key] = tk.BooleanVar(self, key != "vicon")
      modes = capture.MODES[key]
      self.storage[key] = tk.StringVar(self, modes[0])
      ttk.Checkbutton(grid, text=label, variable=self.active[key]).grid(
        row=row, column=0, sticky="w", padx=(0, 28), pady=8
      )
      self.controls[key] = []
      for col, mode in enumerate(modes, 1):
        title = capture.STORAGE[mode]
        if len(modes) == 1:
          control = ttk.Label(grid, text=title)
          control.grid(row=row, column=1, columnspan=2, sticky="w")
        else:
          control = ttk.Radiobutton(
            grid, text=title, value=mode, variable=self.storage[key]
          )
          control.grid(row=row, column=col, sticky="w", padx=(0, 18))
        self.controls[key].append(control)
      self.active[key].trace_add("write", self.update_route)
      self.storage[key].trace_add("write", self.update_route)
    ttk.Separator(body).pack(fill="x", pady=12)
    self.method = ttk.Label(
      body, foreground="#173751", font=("TkDefaultFont", 11, "bold")
    )
    self.method.pack(anchor="w")
    self.info = ttk.Label(body, width=62, justify="left")
    self.info.pack(anchor="w", pady=(6, 16))
    actions = ttk.Frame(body)
    actions.pack(fill="x")
    self.next = ttk.Button(actions, text="下一步", command=self.advance)
    self.next.pack(side="right")
    ttk.Button(actions, text="取消", command=self.destroy).pack(side="right", padx=8)
    self.update_route()
    self.grab_set()
    self.next.focus_set()

  def choices(self):
    return {k: v.get() for k, v in self.storage.items() if self.active[k].get()}

  def update_route(self, *_):
    for key, controls in self.controls.items():
      for control in controls:
        control.state(["!disabled" if self.active[key].get() else "disabled"])
    choices = self.choices()
    try:
      joint = capture.joint(choices)
    except ValueError as exc:
      self.method.configure(text="还需选择录制设备")
      self.info.configure(text=str(exc) + "\n\n")
      self.next.state(["disabled"])
      return
    self.next.state(["!disabled"])
    if joint:
      sd = choices["x3"] == "offline"
      method = capture.CONTINUOUS if sd else capture.RECORDED
      lines = [
        "适用数据 · X3 卡录双镜头与触觉记录的联合采集包"
        if sd
        else "适用数据 · 树莓派录制的 X3 USB 视频与触觉记录",
        "导入方式 · 本地回传目录或树莓派有线直传",
      ]
    else:
      method = "Specialist 原片流程 · " + capture.AUDIO
      lines = [
        "选择从树莓派取回的双镜头 INSV 原片目录。"
        if choices["x3"] == "pi"
        else "选择 X3 双镜头 INSV 原片目录。"
      ]
    if "vicon" in choices:
      lines.append(
        "本机 Vicon 按采集日期、批次和段号匹配。"
        if joint
        else "从本机 Vicon 任务识别日期和前缀。"
      )
    info = "\n".join(lines + [""] * (3 - len(lines)))
    self.method.configure(text=method)
    self.info.configure(text=info)

  def advance(self):
    choices = self.choices()
    self.destroy()
    self.proceed(choices)

"""Recording devices are independent of Vicon and of the transfer transport."""

DEVICES = {"x3": "X3", "tactile": "触觉传感器", "vicon": "Vicon"}
# The first allowed mode is the default. Singletons are fixed in the picker.
MODES = {"x3": ("offline", "pi"), "tactile": ("pi",), "vicon": ("local",)}
STORAGE = {"offline": "离线保存", "pi": "通过树莓派保存", "local": "本机保存"}
AUDIO = "开始音＋结束音"
CONTINUOUS = "单条开始音＋连续媒体时钟，踏板结束（忽略结束音）"
RECORDED = "使用树莓派记录的起止时间（固定）"


def joint(devices):
  if not isinstance(devices, dict) or "x3" not in devices:
    raise ValueError("请勾选 X3。当前工作台需要 X3 视频作为时间基准。")
  if "tactile" in devices and devices["tactile"] not in MODES["tactile"]:
    raise ValueError("触觉传感器只能通过树莓派保存")
  if any(mode not in MODES.get(key, ()) for key, mode in devices.items()):
    raise ValueError("录制设备或保存方式无效")
  # The Pi joint package contains tactile timestamps, camera clock and pedal events.
  # A standalone pair of INSV files has no such clock, even if copied via a Pi.
  return devices.get("tactile") == "pi"


def summary(devices):
  return "  ·  ".join(
    f"{name}（{STORAGE[devices[key]]}）"
    for key, name in DEVICES.items()
    if key in devices
  )


def continuous(cfg):
  return bool(
    cfg.get("local_realign")
    or cfg.get("aligned_origin")
    or (
      cfg.get("online")
      and cfg.get("devices", {}).get("tactile") == "pi"
      and cfg.get("devices", {}).get("x3") == "offline"
    )
  )


def validate(cfg):
  if "devices" not in cfg:
    return  # Legacy tasks retain their original capture contract.
  devices = cfg["devices"]
  if joint(devices) != bool(cfg.get("online")):
    raise ValueError("录制设备与批次类型不一致，请重新选择来源")
  if not cfg.get("online") and (cfg.get("local_realign") or cfg.get("pi")):
    raise ValueError("独立原片不能使用树莓派联合采集窗口")
  if not cfg.get("online") and cfg.get("x3_only", False) != ("vicon" not in devices):
    raise ValueError("Vicon 选择与批次设置不一致")

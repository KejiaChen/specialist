"""A single resolved recipe for the GUI, standalone export and model assets."""

from pathlib import Path

import yaml

if __package__:
  from . import training_export_settings as settings
  from .image_config import VERSION, ImageSpec
else:
  import training_export_settings as settings
  from image_config import VERSION, ImageSpec

DEFAULT_PRESET = "openpi · 末端相对 H50"
EMPTY_STATE = "none"
FILENAME = "dataset.yaml"


def document(r):
  image = settings.image_spec(r).config() if r.get("fov_deg") is not None else None
  return dict(
    version=VERSION,
    preset=r["preset"],
    image=image,
    trajectory=dict(
      fps=r["fps"], chunk_size=r["horizon"], history_steps=r["history_steps"]
    ),
    observation=dict(state=r["states"] or EMPTY_STATE),
    action=dict(representation=r["action"]),
    fr3=dict(calibration=r["calibration"], measured=r["measured"]),
  )


def save(path, recipe):
  path.write_text(yaml.safe_dump(document(recipe), allow_unicode=True, sort_keys=False))


def load(path=None, overrides=None, *, validate=True):
  try:
    doc = yaml.safe_load(path.read_text()) if path else {}
    if not isinstance(doc, dict) or doc.get("version", VERSION) != VERSION:
      raise ValueError("无效的 YAML 配置或版本")
    preset = (overrides or {}).get("preset", doc.get("preset", DEFAULT_PRESET))
    r = settings.builtin_recipe(preset)
    if "preset" not in doc and "preset" not in (overrides or {}):
      r["states"] = []
    # Accept old v1 files but ignore their retired size when resolving overrides.
    if "deco" in doc:
      legacy = doc.pop("deco")
      if not isinstance(legacy, dict) or legacy.keys() - {"input_size"}:
        raise ValueError("旧版 deco 配置含未知字段")
    schema = document(r)
    for key, section in doc.items():
      if key not in schema:
        raise ValueError(f"未知字段 {key}")
      if isinstance(schema[key], dict):
        if not isinstance(section, dict) or section.keys() - schema[key].keys():
          raise ValueError(f"{key} 配置无效或含有未知字段")
        schema[key].update(section)
    img = schema["image"]
    # A saved decision describes an earlier export, never authorize a new one.
    if type(img["allow_black_corners"]) is not bool:
      raise ValueError("image.allow_black_corners 必须是布尔值")
    t = schema["trajectory"]
    state = schema["observation"]["state"]
    if state == EMPTY_STATE:
      state = []
    if not isinstance(state, list) or not all(isinstance(k, str) for k in state):
      raise ValueError("observation.state 必须为 none 或有序列表")
    if (img["projection"], img["crop_center"]) != (
      ImageSpec.projection,
      ImageSpec.crop_center,
    ):
      raise ValueError("仅支持 fisheye / optical_center")
    w, h = img["output_size"]
    r.update(
      fov_deg=img["fov_deg"],
      offset_x=img["offset_x"],
      offset_y=img["offset_y"],
      width=w,
      height=h,
      fps=t["fps"],
      horizon=t["chunk_size"],
      history_steps=t["history_steps"],
      states=state,
      action=schema["action"]["representation"],
    )
    for k, v in schema["fr3"].items():
      if not isinstance(v, str):
        raise ValueError(f"fr3.{k} 需要文件路径")
      if v:
        r[k] = str((path.parent / Path(v).expanduser()).resolve())
    r.update(overrides or {})
    if (
      settings.needs_joints(r)
      and not r["calibration"]
      and not r["measured"]
      and r["action"] != "base_delta"
    ):
      r["calibration"] = str(settings.VIRTUAL)
    settings.image_spec(r)
    if (
      r["action"] not in settings.ACTIONS
      or set(state) - settings.STATES.keys()
      or len(set(state)) != len(state)
    ):
      raise ValueError("无效或重复的观测或动作")
    if validate:
      settings.validate_recipe(r)
    return r
  except (yaml.YAMLError, KeyError, TypeError) as exc:
    raise ValueError(f"导出配置无效 {exc}") from exc

"""Publish a path-independent, uploadable snapshot of a frame export."""

import hashlib
import json
import shutil
from pathlib import Path

import yaml

from .image_config import image_format


def package(stage, template, workspace, *, rows=None):
  config = stage / "config"
  (stage / "meta").rename(config)
  info = json.loads((config / "info.json").read_text())
  # Do not ship local recording names, paths or a nominal window configuration.
  for key in (
    "source_report",
    "mount_layout",
    "calibration_source",
    "export_settings",
    "history_steps",
  ):
    info.pop(key, None)
  info["meta_format"] = image_format(info, packaged=False).version
  (config / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
  reviewed = rows
  rows = config / "episodes.jsonl"
  episodes = [json.loads(line) for line in rows.read_text().splitlines()]
  for ep in episodes:
    ep["state_rrd_digest"] = hashlib.sha256(ep.pop("state_rrd").encode()).hexdigest()
  rows.write_text("".join(json.dumps(ep, ensure_ascii=False) + "\n" for ep in episodes))
  (stage / "export.json").unlink(missing_ok=True)
  if reviewed is not None:
    from .camera_profiles import profiles

    info["camera_profiles"] = profiles(reviewed, episodes, image_format(info).size)
    (config / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
  bundle(stage, template, workspace, calibrated=reviewed is not None)


def bundle(stage, template, workspace, *, calibrated=True):
  from . import recipe_yaml

  tools = stage / "tools"
  tools.mkdir()
  here = Path(__file__).parent
  shutil.copyfile(here / "meta_export.py", tools / "export.py")
  shutil.copyfile(here / "image_config.py", tools / "image_config.py")
  shutil.copyfile(here / "training_windows.py", tools / "training_windows.py")
  for name in (
    "training_export_settings",
    "recipe_yaml",
    "calibrated_video",
    "fov",
    "training_export_joints",
    "joint_kinematics",
  ):
    shutil.copyfile(here / (name + ".py"), tools / (name + ".py"))
  camera = tools / "specialist_camera"
  camera.mkdir()
  (camera / "__init__.py").touch()
  for name in ("mei.py", "image.py"):
    shutil.copyfile(
      here.parents[1] / "packages/specialist_camera/src/specialist_camera" / name,
      camera / name,
    )
  if calibrated:
    shutil.copytree(
      workspace / "specialist_sim/local/models/mujoco_menagerie/franka_fr3",
      tools / "franka_fr3",
    )
    virtual = workspace / "DECO/config/fr3_x3_joint_first_tcp.json"
    shutil.copyfile(virtual, tools / virtual.name)
    recipe_yaml.save(stage / "example.yaml", recipe_yaml.load())
  shutil.copyfile(here / "meta_readme.md", stage / "README.md")
  (tools / "requirements.txt").write_text(
    "numpy>=1.24\nscipy>=1.10\npyarrow>=14\nPyYAML>=6\nav>=12\nopencv-python-headless>=4.8\n# Optional for joint labels: mujoco>=3.2\n"
  )
  cfg = yaml.safe_load(template.read_text())
  cfg["data"].pop("cache_dir", None)
  (tools / "deco_template.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
  # The training hosts need the same frame selection semantics as this checkout.
  readers = tools / "readers"
  readers.mkdir()
  for name in (
    "DECO/lerobot_dataset.py",
    "openpi/src/openpi/training/specialist_dataset.py",
  ):
    shutil.copyfile(workspace / name, readers / Path(name).name)
  with (stage / "SHA256SUMS").open("w") as sums:
    for path in sorted(stage.rglob("*")):
      if path.is_file() and path.name != "SHA256SUMS":
        with path.open("rb") as stream:
          digest = hashlib.file_digest(stream, "sha256").hexdigest()
        sums.write(f"{digest}  {path.relative_to(stage)}\n")

"""Publish a path-independent, uploadable snapshot of a frame export."""

import hashlib
import json
import shutil
from pathlib import Path

import yaml

from ..core.paths import ROOT, TEMPLATES, WORKBENCH
from ..vision.image_config import image_format

# Map repository sources to the stable flat CLI and import names used on training hosts.
PORTABLE_TOOLS = {
  "training/export.py": "export.py",
  "training/settings.py": "training_export_settings.py",
  "training/recipe.py": "recipe_yaml.py",
  "training/windows.py": "training_windows.py",
  "training/joints.py": "training_export_joints.py",
  "training/joint_kinematics.py": "joint_kinematics.py",
  "vision/image_config.py": "image_config.py",
  "vision/calibrated_video.py": "calibrated_video.py",
  "vision/fov.py": "fov.py",
  "vicon/quality.py": "vicon_quality.py",
  "tactile/alignment.py": "tactile_alignment.py",
}
TACTILE_TOOLS = {
  "tactile/xense_reference.py": "xense_reference.py",
  "tactile/generate.py": "generate_tactile.py",
  "tactile/reader.py": "tactile_reader.py",
  "configs/tactile.yaml": "tactile.yaml",
}


def file_identity(path):
  st = path.lstat()
  return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


class VerifiedCopies:
  """Hash the exact byte stream copied from the verified archive into this export."""

  def __init__(self, expected):
    self.expected = expected
    self.written = {}

  def copy(self, source, target):
    if source not in self.expected:
      raise ValueError(f"文件未列入已核验的归档清单：{source}")
    digest = hashlib.sha256()
    size = 0
    with source.open("rb") as src, target.open("xb") as dst:
      while chunk := src.read(1024 * 1024):
        if dst.write(chunk) != len(chunk):
          raise OSError(f"写入不完整：{target}")
        digest.update(chunk)
        size += len(chunk)
    if digest.hexdigest() != self.expected[source] or target.stat().st_size != size:
      raise ValueError(f"复制时文件长度或 SHA-256 不符：{source}")
    self.written[target] = file_identity(target), digest.hexdigest()

  def digest(self, path):
    if path not in self.written:
      return None
    identity, checksum = self.written[path]
    if file_identity(path) != identity:
      raise ValueError(f"复制后文件已改变：{path}")
    return checksum


def package(stage, template, workspace, *, rows=None, copies=None):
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
  bundle(stage, template, workspace, calibrated=reviewed is not None, copies=copies)


def bundle(stage, template, workspace, *, calibrated=True, copies=None):
  from ..training import recipe as recipe_yaml

  tools = stage / "tools"
  tools.mkdir()
  has_tactile = (stage / "sensors").is_dir()
  files = PORTABLE_TOOLS | TACTILE_TOOLS if has_tactile else PORTABLE_TOOLS
  for source, target in files.items():
    shutil.copyfile(WORKBENCH / source, tools / target)
  camera = tools / "specialist_camera"
  camera.mkdir()
  (camera / "__init__.py").touch()
  for name in ("mei.py", "image.py"):
    shutil.copyfile(
      ROOT / "packages/specialist_camera/src/specialist_camera" / name,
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
  readme = (TEMPLATES / "README.md").read_text(encoding="utf-8")
  guide = ""
  if has_tactile:
    shutil.copyfile(TEMPLATES / "TACTILE.md", stage / "TACTILE.md")
    shutil.copytree(TEMPLATES / "tactile_examples", stage / "tactile_examples")
    guide = "[触觉特征图解与使用指南](TACTILE.md)\n\n"
  (stage / "README.md").write_text(
    readme.replace("<!-- TACTILE_GUIDE -->\n\n", guide), encoding="utf-8"
  )
  requirements = [
    "numpy>=1.24",
    "scipy>=1.10",
    "pyarrow>=14",
    "pandas>=2.0",
    "PyYAML>=6",
    "av>=12",
  ]
  if has_tactile:
    # XenseSDK depends on opencv-python. Both OpenCV wheels install the same cv2.
    requirements.extend(["opencv-python>=4.8", "xensesdk==2.4.1"])
  else:
    requirements.append("opencv-python-headless>=4.8")
  requirements.append("# Optional for joint labels: mujoco>=3.2")
  (tools / "requirements.txt").write_text("\n".join(requirements) + "\n")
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
  write_checksums(stage, copies)


def write_checksums(stage, copies):
  pending = set(copies.written) if copies else set()
  with (stage / "SHA256SUMS").open("w") as sums:
    for path in sorted(stage.rglob("*")):
      if path.is_file() and path.name != "SHA256SUMS":
        digest = copies.digest(path) if copies else None
        if digest is None:
          with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        pending.discard(path)
        sums.write(f"{digest}  {path.relative_to(stage)}\n")
  if pending:
    raise ValueError(f"复制后文件缺失：{min(pending)}")

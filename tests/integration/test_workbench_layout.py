"""Compatibility across the desktop, historical scripts and portable mother tools."""

import ast
import os
import subprocess
import sys
from importlib import import_module

import pytest
from scripts.process_workbench.core import jobs, paths
from scripts.process_workbench.mother import builder, package


@pytest.mark.parametrize(
  ("legacy", "canonical"),
  [
    ("workbench_jobs", "core.jobs"),
    ("workbench_training", "mother.builder"),
    ("online_archive", "ingestion.online_archive"),
    ("online_timing", "reconstruction.timing"),
    ("online_mother", "mother.sensors"),
    ("meta_package", "mother.package"),
    ("meta_export", "training.export"),
    ("training_export_settings", "training.settings"),
    ("image_config", "vision.image_config"),
    ("tactile_reader", "tactile.reader"),
    ("vicon_report", "vicon.report"),
    ("specialist_workbench", "ui.main_window"),
  ],
)
def test_old_imports_share_module_state(legacy, canonical):
  old = import_module(f"scripts.process_workbench.{legacy}")
  assert old is import_module(f"scripts.process_workbench.{canonical}")


def test_workstation_paths_and_launchers(tmp_path):
  from scripts.process_workbench.reconstruction import base, pipeline

  assert jobs.WORKER == paths.WORKBENCH / "workbench_jobs.py"
  assert jobs.PYTHON == paths.ROOT / ".venv/bin/python"
  assert builder.ROOT == paths.WORKSPACE
  assert base.PROFILE == pipeline.PROFILE == paths.CONFIGS / "x3_usb4k.json"
  assert base.PROFILE.is_file()
  for name in ("workbench_jobs.py", "view_export.py", "view_vicon.py"):
    subprocess.run(
      [sys.executable, paths.WORKBENCH / name, "--help"],
      cwd=tmp_path,
      env=dict(os.environ, PYTHONPATH=""),
      capture_output=True,
      check=True,
    )


@pytest.mark.parametrize("tactile", [False, True])
def test_relocated_mother_tools(tmp_path, tactile):
  source = tmp_path / "source"
  source.mkdir()
  if tactile:
    (source / "sensors").mkdir()
  package.bundle(source, builder.TEMPLATE, builder.ROOT, calibrated=False)
  root = source.rename(tmp_path / "moved mother")
  tools = root / "tools"
  names = {
    "export.py",
    "training_export_settings.py",
    "training_export_joints.py",
    "training_windows.py",
    "recipe_yaml.py",
    "joint_kinematics.py",
    "vicon_quality.py",
    "image_config.py",
    "fov.py",
    "calibrated_video.py",
    "tactile_alignment.py",
  }
  if tactile:
    names.update(("generate_tactile.py", "tactile_reader.py", "xense_reference.py"))
  assert {p.name for p in tools.glob("*.py")} == names
  assert (tools / "tactile.yaml").is_file() == tactile
  assert "pandas" in (tools / "requirements.txt").read_text()
  for name in names:
    ast.parse((tools / name).read_text(), filename=name, feature_version=(3, 10))
  for name in ("export.py", "generate_tactile.py") if tactile else ("export.py",):
    subprocess.run(
      [sys.executable, tools / name, "--help"],
      cwd=tmp_path,
      env=dict(os.environ, PYTHONPATH="", PYTHONDONTWRITEBYTECODE="1"),
      capture_output=True,
      check=True,
    )
  subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=root, check=True)

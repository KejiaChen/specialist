"""Read the original Tracker export, and defer the aligned RRD until evaluation."""

import hashlib
import math
import sys
from pathlib import Path

from convert_mocap import (
  MotiveBody,
  SyncResult,
  base_tag_ids,
  session_clock,
  write_layer,
)

from specialist.loader.source_cache import identity

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "vicon/processing"))
from vicon_to_motive import read_bodies


def read_source(path: Path, expected=None):
  before = identity(path)
  with path.open("rb") as file:
    digest = hashlib.file_digest(file, "sha256").hexdigest()
  if expected is not None and digest != expected:
    raise ValueError(f"配对后 Vicon 数据已变更，请重新配对：{path}")
  bodies = {name: MotiveBody(name, *data) for name, data in read_bodies(path).items()}
  if identity(path) != before:
    raise ValueError(f"读取过程中 Vicon 文件已变更：{path}")
  return bodies, digest


def materialize(row, vicon: Path, estimate: Path, target: Path):
  """Reproduce the original dual-clock layer without another offset search."""
  source = vicon / row["vicon_file"]
  if source.name != row["vicon_file"] or not source.name.endswith(
    f"_{row['trial']}.csv"
  ):
    raise ValueError(f"Vicon 文件名与配对记录不符：{source}")
  bodies, _ = read_source(source, row["vicon_sha256"])
  name = row["body"]
  corr = float(row["body_corr"])
  offset = float(row["body_offset_s"])
  result = SyncResult(corr, offset, 1.0, corr, float(row["second_corr"]))
  if name not in bodies or not result.ok or not math.isfinite(offset):
    raise ValueError(f"无效的 Vicon 配对记录：{source}")
  paired = {name: (row["slot"], result)}
  clock = session_clock(paired)
  if f"{clock.offset:.5f}" != row["offset_s"] or f"{clock.corr:.3f}" != row["corr"]:
    raise ValueError(f"偏移或相关系数与配对记录不符：{source}")
  write_layer(
    target,
    estimate.stem,
    bodies,
    paired,
    clock,
    "speed",
    source.name,
    base_tag_ids(estimate),
  )

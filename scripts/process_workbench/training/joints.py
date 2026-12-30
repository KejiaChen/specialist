"""Resolve checked FR3 joint labels for one uninterrupted exposure segment in the sim environment."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

if __package__:
  from .joint_kinematics import (
    JOINTS,
    VMAX,
    ForwardKinematics,
    pose_error,
    solve_track,
    transform,
  )
else:
  from joint_kinematics import (
    JOINTS,
    VMAX,
    ForwardKinematics,
    pose_error,
    solve_track,
    transform,
  )

HERE = Path(__file__).resolve().parent
MODEL = HERE / "franka_fr3/fr3.xml"
if not MODEL.is_file():
  MODEL = (
    HERE.parents[3] / "specialist_sim/local/models/mujoco_menagerie/franka_fr3/fr3.xml"
  )
RATE_RTOL = 1e-8
MAX_FK_ERROR = [5.0, 3.0]


def joints(data, calibration, measured):
  fk = ForwardKinematics(dict(model=str(MODEL), flange_site="attachment_site"))
  world_tcp, flange_tcp = data["world_tcp"], data["flange_tcp"]
  if calibration.get("placement") == "align_first_tcp":
    if measured or "base_from_world_xyz_xyzw" in calibration:
      raise ValueError("首帧虚拟放置仅用于连续 IK")
    base_world = (
      fk.flange(np.asarray(calibration["initial_q_rad"]))
      @ flange_tcp
      @ np.linalg.inv(world_tcp[0])
    )
  else:
    base_world = transform(calibration["base_from_world_xyz_xyzw"])
  base_tcp = base_world @ world_tcp
  if measured:
    with np.load(measured, allow_pickle=False) as labels:
      np.testing.assert_array_equal(labels["joint_names"], JOINTS)
      if str(labels["trial"]) != str(data["trial"]):
        raise ValueError("实测关节试次不匹配")
      if not str(data["state_rrd_digest"]):
        raise ValueError("旧版母集没有实测关节来源校验信息，请重新导出母集")
      digest = hashlib.sha256(str(labels["state_rrd"]).encode()).hexdigest()
      if digest != str(data["state_rrd_digest"]):
        raise ValueError("实测关节来源不匹配：state_rrd")
      np.testing.assert_array_equal(labels["capture_time_s"], data["times"])
      np.testing.assert_array_equal(labels["source_image_row"], data["rows"])
      q = labels["q_rad"]
  else:
    q = solve_track(
      fk, base_tcp @ np.linalg.inv(flange_tcp), calibration["initial_q_rad"]
    )
  if (
    q.shape != (len(world_tcp), len(JOINTS))
    or not np.isfinite(q).all()
    or np.any((q < fk.limits[:, 0]) | (q > fk.limits[:, 1]))
  ):
    raise ValueError("关节角无效或超限")
  rate = np.diff(q, axis=0) / np.diff(data["times"])[:, None]
  err = pose_error(fk.flange(q) @ flange_tcp, base_tcp)
  if (
    np.any(abs(rate) > VMAX * (1 + RATE_RTOL))
    or not np.isfinite(err).all()
    or np.any(err.max(axis=0) > MAX_FK_ERROR)
  ):
    raise ValueError("关节速度或 FK 一致性检查失败")
  return q


if __name__ == "__main__":
  source, cfg, measured, dest = sys.argv[1:]
  with np.load(source) as data:
    np.save(dest, joints(data, json.loads(cfg), measured))

"""Portable FR3 FK and continuous IK from DECO export_fr3/x3_joint_absolute."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

JOINTS = [f"fr3_joint{i}" for i in range(1, 8)]


def pose(xyz, matrix):
  transforms = np.broadcast_to(np.eye(4), (*xyz.shape[:-1], 4, 4)).copy()
  transforms[..., :3, :3] = matrix
  transforms[..., :3, 3] = xyz
  return transforms


def pose_error(measured, target):
  translation = (
    np.linalg.norm(measured[..., :3, 3] - target[..., :3, 3], axis=-1) * 1000
  )
  rotation = measured[..., :3, :3].swapaxes(-1, -2) @ target[..., :3, :3]
  angle = (
    Rotation.from_matrix(rotation.reshape(-1, 3, 3))
    .magnitude()
    .reshape(translation.shape)
  )
  return np.stack((translation, np.rad2deg(angle)), axis=-1)


class ForwardKinematics:
  """Use the archived layout's FR3 model and its flange site in robot base coordinates."""

  def __init__(self, layout):
    self.model = mujoco.MjModel.from_xml_path(layout["model"])
    self.data = mujoco.MjData(self.model)
    self.site = self.model.site(layout["flange_site"]).id
    ids = [self.model.joint(name).id for name in JOINTS]
    self.indices = self.model.jnt_qposadr[ids]
    self.limits = self.model.jnt_range[ids]

  def flange(self, q):
    flat = np.asarray(q).reshape(-1, 7)
    frames = np.empty((len(flat), 4, 4))
    for i, angles in enumerate(flat):
      self.data.qpos[self.indices] = angles
      mujoco.mj_kinematics(self.model, self.data)
      frames[i] = np.eye(4)
      frames[i, :3, :3] = self.data.site_xmat[self.site].reshape(3, 3)
      frames[i, :3, 3] = self.data.site_xpos[self.site]
    return frames.reshape(*q.shape[:-1], 4, 4)


# Same joint velocity ceilings as specialist_sim.arm.IkCfg.
VMAX = np.array([2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26])


def transform(values):
  values = np.asarray(values, dtype=float)
  if (
    values.shape != (7,)
    or not np.isfinite(values).all()
    or abs(np.linalg.norm(values[3:]) - 1) > 1e-5
  ):
    raise ValueError("Expected [x,y,z,qx,qy,qz,qw] with a unit quaternion")
  return pose(values[:3], Rotation.from_quat(values[3:]).as_matrix())


def solve_track(fk, targets, seed):
  q = np.asarray(seed, dtype=float).copy()
  if (
    q.shape != (7,)
    or not np.isfinite(q).all()
    or ((q < fk.limits[:, 0]) | (q > fk.limits[:, 1])).any()
  ):
    raise ValueError("Invalid initial_q_rad for FR3")
  out = []
  jac = np.empty((6, fk.model.nv))
  dofs = [fk.model.joint(name).dofadr[0] for name in JOINTS]
  for i, target in enumerate(targets):
    for _ in range(100):
      fk.data.qpos[fk.indices] = q
      mujoco.mj_fwdPosition(fk.model, fk.data)
      dp = target[:3, 3] - fk.data.site_xpos[fk.site]
      dr = Rotation.from_matrix(
        target[:3, :3] @ fk.data.site_xmat[fk.site].reshape(3, 3).T
      ).as_rotvec()
      if np.linalg.norm(dp) < 0.0001 and np.linalg.norm(dr) < 0.001:
        break
      mujoco.mj_jacSite(fk.model, fk.data, jac[:3], jac[3:], fk.site)
      j = jac[:, dofs]
      dq = j.T @ np.linalg.solve(j @ j.T + 1e-5 * np.eye(6), np.r_[dp, dr])
      q = np.clip(q + dq / max(1, np.max(abs(dq)) / 0.1), *fk.limits.T)
    else:
      raise ValueError(f"IK failed at exposure {i}")
    out.append(q.copy())
  return np.array(out)

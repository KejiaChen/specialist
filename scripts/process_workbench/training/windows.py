"""Shared label and metadata transforms for local and portable fixed-window exports."""

import numpy as np
import pyarrow as pa
import yaml
from scipy.spatial.transform import Rotation

if __package__:
  from ..vision.image_config import CHANNELS, WRIST
else:
  from image_config import CHANNELS, WRIST


def arrow_vectors(values):
  array = pa.array(values.ravel())
  for size in reversed(values.shape[1:]):
    array = pa.FixedSizeListArray.from_arrays(array, size)
  return array


def targets_in_anchor(pos, rot, width, anchor_pos, anchor_rot):
  """Broadcast target and anchor arrays. Rot6d stores the first two matrix rows."""
  inverse = anchor_rot.swapaxes(-1, -2)
  delta = (inverse @ (pos - anchor_pos)[..., None])[..., 0]
  rotation = inverse @ rot
  return np.concatenate(
    (delta, rotation[..., :2, :].reshape(*delta.shape[:-1], 6), width[..., None]),
    axis=-1,
  ).astype(np.float32)


def labels(times, positions, rotations, opening, q, recipe, base_world):
  """Oldest to newest through t. The first action targets t+1."""
  h = recipe["horizon"]
  ticks = np.arange(len(times) - h)
  future = ticks[:, None] + np.arange(1, h + 1)
  prev = future - 1
  # Prefix rows supply video context only. Readers skip them as training anchors.
  history = np.maximum(
    0, ticks[:, None] + np.arange(1 - recipe.get("history_steps", 1), 1)
  )
  states = []
  for field in recipe["states"]:
    if field == "ee_pose":
      values = np.concatenate((positions, rotations[:, :2, :].reshape(-1, 6)), axis=-1)[
        history
      ]
    elif field == "ee_relative":
      values = targets_in_anchor(
        positions[history],
        rotations[history],
        opening[history],
        positions[ticks, None],
        rotations[ticks, None],
      )[..., :9]
    elif field == "joint_position":
      values = q[history]
    else:
      values = opening[history, None]
    states.append(values)
  action = recipe["action"]
  if action == "ee_relative":
    chunk = targets_in_anchor(
      positions[future],
      rotations[future],
      opening[future],
      positions[ticks, None],
      rotations[ticks, None],
    )
  else:
    if action == "joint_velocity":
      motion = (q[future] - q[prev]) / (times[future] - times[prev])[..., None]
    elif action == "joint_absolute":
      motion = q[future]
    else:
      dpos = np.diff(positions, axis=0)
      if action == "base_delta":
        rot = base_world[:3, :3] @ rotations
        dr = rot[1:] @ rot[:-1].transpose(0, 2, 1)
        dp = dpos @ base_world[:3, :3].T
      else:
        inv = rotations[:-1].transpose(0, 2, 1)
        dr = inv @ rotations[1:]
        dp = (inv @ dpos[..., None])[..., 0]
      motion = np.column_stack((dp, Rotation.from_matrix(dr).as_rotvec()))[prev]
    chunk = np.concatenate((motion, opening[future, None]), axis=-1)
  history_values = np.concatenate(states, axis=-1).astype("float32") if states else None
  return history_values, chunk.astype("float32")


def window_table(
  n, seg_id, idx, total, captures, picked, hist, chunk, fps, stride=None
):
  ticks = np.arange(len(chunk))
  cols = dict(
    trial=[n] * len(chunk),
    segment_index=np.full(len(chunk), seg_id),
    episode_index=np.full(len(chunk), idx),
    frame_index=ticks,
    index=total + ticks,
    task_index=np.zeros_like(ticks),
    timestamp=(ticks / fps).astype("float32"),
    capture_time_s=captures,
    source_image_row=picked,
    source_tick=ticks,
    action=arrow_vectors(chunk[:, 0]),
  )
  cols["action.chunk"] = arrow_vectors(chunk)
  if hist is not None:
    cols["observation.state"] = arrow_vectors(hist[:, -1])
    cols["observation.state.history"] = arrow_vectors(hist)
  if stride is not None:
    cols["video_frame_index"] = ticks * stride
  return pa.table(cols)


def write_deco_config(root, published, recipe, info, template):
  cfg = yaml.safe_load(template.read_text())
  model, data = cfg["model"], cfg["data"]
  reader = data["reader"]
  size = [recipe["height"], recipe["width"]]
  if info["features"][WRIST]["shape"] != size + [CHANNELS]:
    raise ValueError("DECO 输入尺寸与导出视频元数据不一致")
  model.update(
    img_size=size.copy(),
    chunk_size=recipe["horizon"],
    observation_steps=recipe.get("history_steps", 1),
  )
  cfg["img"]["img_size"] = size
  data["cache_dir"] = str(
    published.parent / (published.name + f"_{size[1]}x{size[0]}_cache")
  )
  reader.update(
    image_shape=size + [CHANNELS],
    acceptance=info["acceptance"],
    history_steps=recipe.get("history_steps", 1),
  )
  if "frame_format" in info:
    data.pop("chunk_size")
    for key in (
      "window_action_key",
      "window_state_key",
      "action_representation",
      "window_horizon",
    ):
      reader.pop(key)
    reader["frame_format"] = info["frame_format"]
  else:
    obs = info["features"].get("observation.state", {}).get("shape", [0])
    act = info["features"]["action"]["shape"]
    data["chunk_size"] = recipe["horizon"]
    model.update(obs_state=bool(obs[0]), observation_dim=obs[0], action_dim=act[0])
    reader.update(
      state_shape=obs,
      action_shape=act,
      action_representation=recipe["action"],
      window_horizon=recipe["horizon"],
    )
    if not obs[0]:
      reader.pop("window_state_key")
  # Each retained DP downsampling stage must divide the requested horizon.
  while recipe["horizon"] % (2 ** (len(model["dim_list"]) - 1)):
    model["dim_list"].pop()
  (root / "deco.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

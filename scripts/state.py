"""Write a session's state layer from its base recording and estimate layer.

Usage:
    uv run python scripts/state.py --base dataset/base/<session-id>.rrd \
        --output-dir dataset
"""

import fcntl
import json
import os
import sys
import tempfile
from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import rerun as rr
import tyro
from rerun.chunk import Chunk
from rerun.urdf import UrdfTree
from scipy.spatial.transform import Rotation, Slerp
from specialist_camera import MASK_RADIUS, to_image
from specialist_dataset import schema
from specialist_dataset.frames import LensVideo, decode_samples
from specialist_dataset.layer import (
  FINGER_JOINTS,
  State,
  encode,
  hand_chunks,
  write_layer,
)
from specialist_dataset.read import Recording, read_anchors, read_keyframe_poses
from specialist_dataset.state import (
  finger,
  hands,
  hold_interval,
  image_frames,
  lattice_brackets,
  lerp,
  opening,
  tap_burst,
)
from specialist_dataset.trim import trim_manifest_path

from specialist.record.asset import resolve_urdf_path, urdf_sha
from specialist.record.layer import git_sha
from specialist.record.session import SessionRecording, fps_from_times
from specialist.vi_ba.features import cpu_budget
from specialist.vi_ba.geometry import canonical
from specialist.vi_ba.single_camera import stage_timer

if __package__:
  from .process_workbench.vision.image_config import CURRENT, STATE_HZ
else:
  from process_workbench.vision.image_config import CURRENT, STATE_HZ

Float64Array = npt.NDArray[np.float64]
Int64Array = npt.NDArray[np.int64]

_LENS: schema.LensName = "rear"


@dataclass
class Args:
  """One session's state layer."""

  base: Path

  # The estimate layer; defaults to estimate/<session-id>.rrd in the base's dataset.
  estimate: Path | None = None

  # Dataset root; the layer lands as state_s<scale>_r<f-row>/<session-id>.rrd.
  output_dir: Path = Path("logs")

  # Lens pixels per stored pixel.
  scale: int = CURRENT.scale

  # Rows per second: the rate a policy's loop runs at.
  f_row: float = float(STATE_HZ)

  # Seconds kept clear of the bracket gestures at each end of the window.
  margin: float = 1.0

  # The gripper URDF; defaults to the packaged description.
  urdf_path: Path | None = None

  # Replace an existing layer.
  overwrite: bool = False

  # Original single-camera master INSV carrying the start/end markers.
  audio_source: Path | None = None

  # Confirmed audio boundaries on this trial base's original X3 video clock.
  trial_manifest: Path | None = None

  @property
  def uses_audio_window(self) -> bool:
    return self.audio_source is not None or self.trial_manifest is not None


@contextmanager
def refusing(where: str = "") -> Iterator[None]:
  """Exit with any ``ValueError``'s message, prefixed by ``where``."""
  try:
    yield
  except ValueError as exc:
    raise SystemExit(f"{where}: {exc}" if where else str(exc)) from exc


def finger_pair(estimate: Recording, slot: str) -> tuple[Any, Any]:
  """Both fingers' solved angle series."""
  left, right = (
    estimate.values(schema.gripper_part(slot, part), "angle", 1)
    for part in FINGER_JOINTS
  )
  return finger(left[0], left[1][:, 0]), finger(right[0], right[1][:, 0])


def online_opening(pair, exposures, at):
  """Interpolate only between adjacent X3 observations of both fingers."""
  if pair is None:
    return np.full(len(at), np.nan)
  clock = np.rint(exposures * 1e9).astype(np.int64)
  angles = []
  for t, values in pair:
    ns = np.rint(t * 1e9).astype(np.int64)
    # The solver serializes seconds by truncation, which can lose one ns.
    index = np.searchsorted(clock, ns - 1)
    if (
      np.any(index >= len(clock))
      or np.any(np.abs(clock[index] - ns) > 1)
      or np.any(np.diff(index) <= 0)
    ):
      raise ValueError("视觉开度与 X3 曝光时刻不符")
    dense = np.full(len(clock), np.nan)
    dense[index] = values
    angles.append(np.interp(at, exposures, dense, left=np.nan, right=np.nan))
  return (angles[0] - angles[1]) / 2


def stored_width(session: SessionRecording, slots: list[str], scale: int) -> int:
  """Scaled frame width per hand; refuses unequal, non-square or indivisible frames."""
  shapes = {slot: session.decoded_shape(slot, _LENS) for slot in slots}
  for slot, (height, width) in shapes.items():
    if width % scale or height % scale:
      raise SystemExit(
        f"--scale {scale} does not divide {slot}'s {width}x{height} frames"
      )
  if len(set(shapes.values())) != 1:
    raise SystemExit(f"the lenses decode to different frames, {shapes}")
  height, width = shapes[slots[0]]
  if height != width:
    raise SystemExit(f"the {_LENS} lens decodes {width}x{height} frames, not a square")
  return width // scale


def hand_slots(
  slots: list[str],
  keyframes: dict[str, Any],
  places: dict[str, Any],
) -> tuple[str | None, str]:
  """The slots on the ``(left, right)`` hands; a lone camera rode the right."""
  if len(slots) == 1:
    return None, slots[0]
  with refusing():
    return hands(keyframes, places)


# Decoders per lens, and the frames each may hold ahead of its encoders.
_DECODE_SEGMENTS = 4
_ENCODE_AHEAD = 32


def image_blobs(video: LensVideo, samples: Int64Array, scale: int) -> list[bytes]:
  """One JPEG per sample of ``samples``, in order, decoded and encoded on threads."""

  def frame_blob(frame: Any) -> bytes:
    return encode(to_image(frame.to_ndarray(format="rgb24"), scale))

  def segment(run: Int64Array) -> list[bytes]:
    blobs: list[bytes] = []
    pending: deque[Future[bytes]] = deque()
    for _, frame in decode_samples(video, run):
      pending.append(encoders.submit(frame_blob, frame))
      if len(pending) >= _ENCODE_AHEAD:
        blobs.append(pending.popleft().result())
    blobs.extend(future.result() for future in pending)
    return blobs

  runs = [run for run in np.array_split(samples, _DECODE_SEGMENTS) if run.size]
  with (
    ThreadPoolExecutor(max(4, cpu_budget() // 4)) as encoders,
    ThreadPoolExecutor(len(runs)) as decoders,
  ):
    return [blob for part in decoders.map(segment, runs) for blob in part]


def frame_rows(
  times: Float64Array, fps: float, f_row: float
) -> tuple[Int64Array, Int64Array]:
  """Each frame's label row (nominal session-frame time) and capture row (own time)."""
  nominal = np.rint(times * fps) / fps
  return (
    np.rint(nominal * f_row).astype(np.int64),
    np.rint(times * f_row).astype(np.int64),
  )


def angular_velocity(times: Float64Array, rotations: Rotation) -> Float64Array:
  """The world-frame rotation rate by central difference, one-sided at the two ends."""
  if len(times) < 3:
    raise ValueError(f"a rotation rate needs three instants, got {len(times)}")
  span = (rotations[2:] * rotations[:-2].inv()).as_rotvec()
  out: Float64Array = np.empty((len(times), 3))
  out[1:-1] = span / (times[2:] - times[:-2])[:, None]
  out[0] = (rotations[1] * rotations[0].inv()).as_rotvec() / (times[1] - times[0])
  out[-1] = (rotations[-1] * rotations[-2].inv()).as_rotvec() / (times[-1] - times[-2])
  return out


def lattice_state(
  state: State, f_row: float, window: tuple[float, float]
) -> tuple[Int64Array, State]:
  """Rows in ``window`` and the state there: rotation slerped, the rest lerped."""
  t, position, quaternion, lin_vel, ang_vel = state
  rows, before, weight = lattice_brackets(t, f_row, window)
  instants = rows / f_row
  turn = Slerp(t, Rotation.from_quat(quaternion))(instants)
  return rows, (
    instants,
    lerp(position, before, weight),
    canonical(turn.as_quat()),
    lerp(lin_vel, before, weight),
    lerp(ang_vel, before, weight),
  )


def gripper_state(estimate: Recording, slot: str) -> State:
  """The base-tag frame's world pose and twist at the estimate's instants."""
  body = schema.camera(slot)
  t, world_t_body = estimate.values(body, schema.POSE_TRANSLATION, 3)
  t_rot, world_q_body = estimate.values(body, schema.POSE_QUATERNION, 4)
  t_vel, v_world = estimate.values(schema.lin_vel(slot), "lin_vel", 3)
  if not (np.array_equal(t, t_rot) and np.array_equal(t, t_vel)):
    raise SystemExit(
      f"{slot}: the trajectory's translation, rotation and velocity sit on "
      "different instants"
    )
  tag = estimate.row(schema.base_tag(slot))
  if not tag:
    raise SystemExit(f"{estimate.path} holds no base tag for {slot}")
  world_R_body = Rotation.from_quat(world_q_body)
  body_R_tag = Rotation.from_quat(np.asarray(tag[schema.POSE_QUATERNION]).reshape(4))
  arm = world_R_body.apply(np.asarray(tag[schema.POSE_TRANSLATION]).reshape(3))
  omega = angular_velocity(t, world_R_body)
  return (
    t,
    world_t_body + arm,
    (world_R_body * body_R_tag).as_quat(),
    v_world + np.cross(omega, arm),
    omega,
  )


def usable_window(
  boundaries: tuple[float, float],
  times: dict[str, Float64Array],
  keyframes: dict[str, Float64Array],
  fingers: dict[str, tuple[Any, Any]],
) -> tuple[float, float]:
  """Intersect the requested training boundaries with every series."""
  return (
    max(
      boundaries[0],
      max(float(t[0]) for t in times.values()),
      max(k[0] for k in keyframes.values()),
      max(float(t[0]) for pair in fingers.values() for t, _ in pair),
    ),
    min(
      boundaries[1],
      min(float(t[-1]) for t in times.values()),
      min(k[-1] for k in keyframes.values()),
      min(float(t[-1]) for pair in fingers.values() for t, _ in pair),
    ),
  )


def frames_on_rows(
  times: dict[str, Float64Array],
  frames: dict[str, Int64Array],
  fps: float,
  f_row: float,
  lo: int,
  hi: int,
) -> npt.NDArray[np.bool_]:
  """The shared frames whose label and capture rows all fall in ``[lo, hi]``."""
  kept = np.ones(len(next(iter(frames.values()))), dtype=bool)
  for slot, picked in frames.items():
    label, capture = frame_rows(times[slot][picked], fps, f_row)
    kept &= (label >= lo) & (label <= hi) & (capture >= lo) & (capture <= hi)
  return kept


def _one(value: Any) -> str:
  return str(np.asarray(value).reshape(-1)[0])


def same_urdf(estimate: Recording, slots: list[str], urdf: Path) -> str:
  """The digest of ``urdf``; refuse an estimate whose slots were solved with another."""
  digest = urdf_sha(urdf)
  for slot in slots:
    solved = _one(estimate.row(schema.gripper(slot)).get("urdf_sha", ["unknown"]))
    if solved != digest:
      raise SystemExit(
        f"{estimate.path} solved {slot} with URDF sha256 {solved}, but {urdf} "
        f"has sha256 {digest}; pass the solve's --urdf-path"
      )
  return digest


def layer_account(
  args: Args,
  estimate: Recording,
  urdf_sha: str,
  session: SessionRecording,
  layer: str,
  window: tuple[float, float],
  covered: float,
) -> dict[str, Any]:
  """The ``state`` property: config, provenance, stamps and kept fraction."""
  run = estimate.property(schema.ESTIMATE)
  return {
    "config": layer,
    "f_row": args.f_row,
    "scale": args.scale,
    "mask_radius": MASK_RADIUS,
    "side": _LENS,
    "margin": 0.0 if args.uses_audio_window else args.margin,
    "state_boundary": "audio" if args.uses_audio_window else "hold-tap",
    "duration": window[1] - window[0],
    "kept": (window[1] - window[0]) / covered,
    "git_sha": git_sha(),
    "rerun_version": rr.__version__,
    "estimate_git_sha": _one(run["git_sha"]),
    "urdf_sha": urdf_sha,
    "converted_at": session.converted_at,
    "estimated_at": _one(run["estimated_at"]),
    "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
  }


def warn_gesture_timing(
  span: tuple[float, float], hold_ends: dict[str, float], tap_peak: float
) -> None:
  start, end = span
  duration = end - start
  for slot, instant in hold_ends.items():
    if instant > start + 0.2 * duration:
      print(
        f"警告：{slot} Hold 结束于 {instant:.6f} s（原片 {(instant - start) / duration:.2%}），晚于 20%。",
        file=sys.stderr,
      )
  if tap_peak < start + 0.8 * duration:
    print(
      f"警告：Tap 首峰位于 {tap_peak:.6f} s（原片 {(tap_peak - start) / duration:.2%}），早于 80%。",
      file=sys.stderr,
    )


def publish_state(
  path: Path,
  session_id: str,
  account: dict[str, Any],
  chunks: list[Chunk],
  overwrite: bool,
) -> None:
  destination = path.parent.parent
  destination.mkdir(parents=True, exist_ok=True)
  lock = os.open(destination, os.O_RDONLY)
  try:
    fcntl.flock(lock, fcntl.LOCK_EX)
    if path.exists() and not overwrite:
      raise SystemExit(f"{path} exists; pass --overwrite to replace it")
    manifest = trim_manifest_path(destination)
    if manifest.is_file():
      source = Path(json.loads(manifest.read_text())["source_layers"]["base"])
      # Keep historical replay information while another layer still uses it.
      if source.stem == session_id and not any(
        other != path for other in destination.glob(f"state_s*_r*/{path.name}")
      ):
        with tempfile.TemporaryDirectory(dir=destination) as staging:
          staged = Path(staging) / path.name
          write_layer(staged, session_id, account, chunks)
          path.parent.mkdir(exist_ok=True)
          backup = Path(staging) / "previous-manifest.json"
          manifest.replace(backup)
          try:
            staged.replace(path)
          except OSError:
            backup.replace(manifest)
            raise
        return
    write_layer(path, session_id, account, chunks)
  finally:
    os.close(lock)


def main(args: Args) -> None:
  sys.stdout.reconfigure(line_buffering=True)  # type: ignore[union-attr]
  stage = tempfile.TemporaryDirectory(prefix="lenses-")
  lap = stage_timer()
  session = SessionRecording(args.base, Path(stage.name))
  slots = session.slots
  if not 1 <= len(slots) <= 2:
    raise SystemExit(f"the state layer takes one or two cameras, got {slots}")
  estimate_path = args.estimate or schema.layer_rrd(
    args.base.parent.parent, schema.ESTIMATE, session.session_id
  )
  poses = read_keyframe_poses(estimate_path)
  if missing := [s for s in slots if s not in poses.kf_times_by_slot]:
    raise SystemExit(f"{estimate_path} holds no keyframe poses for {missing}")
  keyframes = {s: poses.kf_times_by_slot[s] for s in slots}
  lap("keyframe poses read")

  with ThreadPoolExecutor(len(slots)) as lenses:
    times = dict(
      zip(
        slots,
        lenses.map(lambda slot: session.lens_times(slot, _LENS), slots),
        strict=True,
      )
    )
  fps = fps_from_times(times[slots[0]])
  width = stored_width(session, slots, args.scale)
  lap("lens times read")
  layer = schema.state_layer(args.scale, args.f_row)
  out_path = schema.layer_rrd(args.output_dir, layer, session.session_id)
  if out_path.exists() and not args.overwrite:
    raise SystemExit(f"{out_path} exists; pass --overwrite to replace it")

  urdf = resolve_urdf_path(args.urdf_path)
  estimate = Recording(estimate_path)
  digest = same_urdf(estimate, slots, urdf)
  manifest = json.loads(args.trial_manifest.read_text()) if args.trial_manifest else {}
  online = manifest.get("online") is True
  grippers: dict[str, State] = {}
  fingers: dict[str, tuple[Any, Any]] = {}
  for slot in slots:
    with refusing(slot):
      try:
        fingers[slot] = finger_pair(estimate, slot)
      except KeyError, ValueError:
        if not online:
          raise
        print(f"{slot} 缺少双指视觉角度，保留位姿")
      grippers[slot] = gripper_state(estimate, slot)
  lap("gripper states")
  if args.trial_manifest is not None:
    if args.audio_source is not None:
      raise SystemExit("请选择 trial-manifest 或 audio-source 中的一种")
    if (
      manifest.get("status") != "ready"
      or manifest.get("session_id") != session.session_id
    ):
      raise SystemExit("试次清单状态或会话 ID 与 base 不匹配")
    start, end = map(float, manifest["task_window_s"])
    if not np.isfinite([start, end]).all() or not 0 <= start < end:
      raise SystemExit("试次清单的任务时间窗无效")
    boundaries = (start, end)
    print(f"试次 {manifest['trial']} 有效窗口 {start:.3f} .. {end:.3f} s")
  elif args.audio_source is not None:
    with refusing():
      boundaries = session.audio_marker_window(args.audio_source)
    print(
      f"音频标记 {args.audio_source.name}: {boundaries[0]:.3f} .. {boundaries[1]:.3f} s"
    )
  else:
    anchors = np.stack([p[:3, 3] for p in read_anchors(estimate_path).poses.values()])
    imus = {slot: session.imu(slot) for slot in slots}
    span = (
      min(float(i.t[0]) for i in imus.values()),
      max(float(i.t[-1]) for i in imus.values()),
    )
    hold_ends = {}
    for slot, gripper in grippers.items():
      with refusing(slot):
        distance = np.linalg.norm(gripper[1][:, None] - anchors[None], axis=2).min(
          axis=1
        )
        _, hold_ends[slot] = hold_interval(
          gripper[0], distance, np.linalg.norm(gripper[3], axis=1)
        )
    with refusing():
      burst = tap_burst(
        {slot: i.t for slot, i in imus.items()},
        {slot: i.accel for slot, i in imus.items()},
      )
    warn_gesture_timing(span, hold_ends, burst.strike)
    last_hold = max(hold_ends.values())
    if last_hold >= burst.start:
      raise SystemExit("Hold 必须在 Tap 开始前结束，无法形成训练窗口")
    # Exclude the first impact sample even when the requested margin is zero.
    boundaries = (last_hold + args.margin, burst.start - max(args.margin, 1e-9))

  if online:
    if len(slots) != 1:
      raise SystemExit("在线采集仅支持单机 X3")
    slot = slots[0]
    window = (
      max(boundaries[0], times[slot][0], keyframes[slot][0]),
      min(boundaries[1], times[slot][-1], keyframes[slot][-1]),
    )
  else:
    window = usable_window(boundaries, times, keyframes, fingers)
  lap("window")
  with refusing():
    frames = (
      {s: np.arange(len(t)) for s, t in times.items()}
      if online
      else image_frames(times, fps, window)
    )
  left, right = hand_slots(
    slots, keyframes, {s: poses.kf_translations_by_slot[s] for s in slots}
  )
  named = f"right {right}" if left is None else f"left {left}, right {right}"
  print(
    f"session {session.session_id}: {layer}, window [{window[0]:.2f}, "
    f"{window[1]:.2f}] s, {named}"
  )

  covered = min(float(t[-1]) for t in times.values()) - max(
    float(t[0]) for t in times.values()
  )
  account = layer_account(args, estimate, digest, session, layer, window, covered)

  if online:
    account.update(state_boundary="online", origin_pi_ns=manifest["origin_pi_ns"])
  if args.trial_manifest is not None:
    account.update(
      trial_manifest="online.json" if online else str(args.trial_manifest),
      marker_start_s=boundaries[0],
      marker_end_s=boundaries[1],
    )
  elif args.audio_source is not None:
    account.update(
      audio_source=args.audio_source.name,
      marker_start_s=boundaries[0],
      marker_end_s=boundaries[1],
    )

  states: dict[str, tuple[Int64Array, State]] = {}
  for slot in slots:
    with refusing(slot):
      states[slot] = lattice_state(grippers[slot], args.f_row, window)
  lo = max(int(rows[0]) for rows, _ in states.values())
  hi = min(int(rows[-1]) for rows, _ in states.values())
  kept = frames_on_rows(times, frames, fps, args.f_row, lo, hi)
  if args.trial_manifest is not None:
    for slot, picked in frames.items():
      kept &= (times[slot][picked] >= window[0]) & (times[slot][picked] <= window[1])
  elif args.audio_source is None:
    # Frame labels and capture rows are rounded. Check the actual capture clock too.
    for slot, picked in frames.items():
      kept &= times[slot][picked] <= boundaries[1]
  frames = {slot: picked[kept] for slot, picked in frames.items()}

  chunks: list[Chunk] = []
  rode = [(h, c) for h, c in zip(schema.HANDS, (left, right), strict=True) if c]

  def hand_blobs(slot: str) -> list[bytes]:
    video = session.lens_video(slot, _LENS)
    if not np.array_equal(video.times, times[slot]):
      raise RuntimeError(
        f"{slot}: the {_LENS} lens's frame times changed between two reads"
      )
    return image_blobs(video, frames[slot], args.scale)

  with ThreadPoolExecutor(len(slots)) as pool:
    blobs_by_slot = dict(zip(slots, pool.map(hand_blobs, slots), strict=True))
  lap("images")
  for hand, slot in rode:
    frame_times = times[slot][frames[slot]]
    blobs = blobs_by_slot[slot]
    all_rows, (t, position, quaternion, lin_vel, ang_vel) = states[slot]
    held = (all_rows >= lo) & (all_rows <= hi)
    state = (t[held], position[held], quaternion[held], lin_vel[held], ang_vel[held])
    valid = None
    if online:
      opened = online_opening(fingers.get(slot), times[slot], state[0])
      valid = np.isfinite(opened)
    else:
      with refusing(slot):
        opened = opening(*fingers[slot], state[0])
    chunks += hand_chunks(
      hand,
      slot,
      UrdfTree.from_file_path(str(urdf), frame_prefix=f"{slot}_"),
      (frame_times, *frame_rows(frame_times, fps, args.f_row)),
      blobs,
      all_rows[held],
      state,
      opened,
      width,
      opening_valid=valid,
    )
    print(
      f"  {hand} ({slot}): {len(blobs)} images, {sum(map(len, blobs)) / 1e6:.1f} MB, "
      f"rows [{lo}, {hi}]"
    )
  publish_state(out_path, session.session_id, account, chunks, args.overwrite)
  session.close()
  stage.cleanup()
  lap("layer written")
  print(f"Wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
  main(tyro.cli(Args))

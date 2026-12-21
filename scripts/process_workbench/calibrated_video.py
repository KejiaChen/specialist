"""Preflight every lens before writing the first output episode."""

import hashlib
import json
import math
from dataclasses import asdict, replace
from fractions import Fraction

if __package__:
  from .fov import Camera, plan, process
  from .image_config import HFOV_LIMIT_DIGITS, VERSION, VIDEO_HZ, WRIST
else:
  from fov import Camera, plan, process
  from image_config import HFOV_LIMIT_DIGITS, VERSION, VIDEO_HZ, WRIST

CODEC = "libx264"
PIX_FMT = "yuv420p"
ENCODING = {"crf": "17", "preset": "veryfast"}
THREADS = 2


def preflight(info, episodes, spec):
  db = info.get("camera_profiles")
  if not db or db.get("version") != VERSION:
    raise ValueError("缺少相机标定或版本不匹配，请使用已标定的 Meta")
  cameras = {}
  for ep in episodes:
    trial = ep["trial"]
    ref = db["trials"].get(trial)
    if (
      not ref
      or not ref.get("state_rrd_digest")
      or ref["state_rrd_digest"] != ep.get("state_rrd_digest")
    ):
      raise ValueError(f"标定与试次 {trial} 不匹配")
    data = db["devices"][ref["key"]]
    if (
      hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
      != ref["key"]
    ):
      raise ValueError(f"试次 {trial} 标定校验未通过")
    cam = Camera.load(data)
    if info["features"][WRIST]["shape"][:2] != [cam.size, cam.size]:
      raise ValueError(f"{cam.serial} 标定与源图尺寸不匹配")
    plan(cam, spec)
    cameras[trial] = cam
  return cameras


def corner_warning(info, episodes, spec):
  """Inspect actual integer crops without authorizing any output."""
  probe = replace(spec, allow_black_corners=True)
  cameras = preflight(info, episodes, probe)
  crops = {cam: plan(cam, probe) for cam in set(cameras.values())}
  affected = sum(crops[cam].black_corners for cam in cameras.values())
  if not affected:
    return None
  # Round down so copying the displayed limit cannot introduce a black corner.
  limit = min(roi.max_deg for roi in crops.values())
  digits = HFOV_LIMIT_DIGITS
  scale = 10**digits
  maximum = math.floor(limit * scale) / scale
  return (
    f"HFOV {spec.fov_deg:g}° 会使 {affected}/{len(cameras)} 个试次出现黑角。"
    f"当前尺寸和偏移下，全部相机的无黑角上限为 {maximum:.{digits}f}°。"
  )


def encode(source, dest, camera, spec, length):
  import av

  dest.parent.mkdir(parents=True, exist_ok=True)
  with av.open(str(source)) as src, av.open(str(dest), mode="w") as out:
    stream = src.streams.video[0]
    stream.thread_count = THREADS
    if stream.average_rate != Fraction(VIDEO_HZ):
      raise ValueError(f"Unexpected video rate: {source}")
    enc = out.add_stream(CODEC, rate=VIDEO_HZ, options=ENCODING)
    enc.thread_count = THREADS
    enc.width, enc.height = spec.output_size
    enc.pix_fmt = PIX_FMT
    count = 0
    for frame in src.decode(stream):
      if frame.pts is None or frame.pts * stream.time_base * VIDEO_HZ != count:
        raise ValueError(f"Video timestamps not aligned: {source}, frame {count}")
      array = process(frame.to_ndarray(format="bgr24"), camera, spec)
      output = av.VideoFrame.from_ndarray(array, format="bgr24")
      output.pts = count
      for packet in enc.encode(output):
        out.mux(packet)
      count += 1
    for packet in enc.encode():
      out.mux(packet)
    if count != length:
      raise ValueError(f"{source}: expected {length} frames, got {count}")
  with av.open(str(dest)) as check:
    stream = check.streams.video[0]
    if stream.frames != length or (stream.width, stream.height) != spec.output_size:
      raise ValueError(f"Invalid encoded video: {dest}")
  return dict(
    serial=camera.serial, source_size=camera.size, **asdict(plan(camera, spec))
  )

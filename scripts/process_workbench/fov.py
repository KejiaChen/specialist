"""Shared calibrated crop in native fisheye pixels. Sizes use (width, height)."""

import math
from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np
from specialist_camera.image import MASK_RADIUS
from specialist_camera.mei import MeiParams, mei_project, mei_unproject

if __package__:
  from .image_config import (
    ANGLE_TOLERANCE,
    CHANNELS,
    CROP_CACHE,
    PIXEL_TOLERANCE,
    REAR,
    ImageSpec,
  )
else:
  from image_config import (
    ANGLE_TOLERANCE,
    CHANNELS,
    CROP_CACHE,
    PIXEL_TOLERANCE,
    REAR,
    ImageSpec,
  )


@dataclass(frozen=True)
class Camera:
  serial: str
  size: int
  lens: str
  params: MeiParams

  @classmethod
  def load(cls, data):
    return cls(**dict(data, params=MeiParams(**data["params"])))

  def __post_init__(self):
    p = self.params
    if (
      not self.serial
      or self.lens != REAR
      or type(self.size) is not int
      or self.size <= 0
      or not all(math.isfinite(x) for x in asdict(p).values())
      or min(p.fx, p.fy) <= 0
      or not (0 < p.cx < self.size and 0 < p.cy < self.size)
    ):
      raise ValueError(f"Invalid rear lens calibration: {self.serial}")


@dataclass(frozen=True)
class Crop:
  x: int
  y: int
  width: int
  height: int
  actual_deg: float
  max_deg: float
  black_corners: bool


@lru_cache(maxsize=CROP_CACHE)
def plan(camera: Camera, image: ImageSpec) -> Crop:
  """Enumerate integer widths. Test the whole rectangular support before resizing."""
  p, size = camera.params, camera.size
  w, h = image.output_size
  cx = p.cx + image.offset_x * size
  cy = p.cy + image.offset_y * size
  if not 0 < cx < size or not 0 < cy < size:
    raise ValueError(f"{camera.serial}: center outside image, max HFOV 0°")
  widths = np.arange(1, size + 1)
  heights = np.maximum(1, np.rint(widths * h / w).astype(int))
  left = np.rint(cx - widths / 2).astype(int)
  top = np.rint(cy - heights / 2).astype(int)
  right, bottom = left + widths, top + heights
  radius = size / 2
  dx = np.maximum(radius - left, right - radius) - 0.5
  dy = np.maximum(radius - top, bottom - radius) - 0.5
  valid = (left >= 0) & (top >= 0) & (right <= size) & (bottom <= size)
  inside_disc = dx**2 + dy**2 <= (size * MASK_RADIUS) ** 2
  mid = top + heights / 2
  pixels = np.concatenate([np.column_stack((edge, mid)) for edge in (left, right)])
  rays = mei_unproject(pixels, p)
  a, b = np.split(rays, 2)
  angles = np.rad2deg(np.arccos(np.clip(np.sum(a * b, axis=1), -1, 1)))
  errors = np.linalg.norm(mei_project(rays, p) - pixels, axis=1)
  valid &= np.isfinite(angles) & (errors.reshape(2, -1).max(axis=0) <= PIXEL_TOLERANCE)
  safe = valid & inside_disc
  limit = float(angles[safe].max(initial=0))
  # Preserve the original safe crop whenever the requested angle fits.
  choices = safe if image.fov_deg <= limit else valid
  delta = np.where(choices, abs(angles - image.fov_deg), np.inf)
  i = np.argmin(delta)
  if delta[i] > ANGLE_TOLERANCE:
    raise ValueError(
      f"{camera.serial}: 原图范围或标定无法表示 HFOV {image.fov_deg:g}°，"
      f"请减小角度或调整偏移量（无黑角上限 {limit:.3f}°）"
    )
  corners = not bool(inside_disc[i])
  if corners and not image.allow_black_corners:
    raise ValueError(
      f"{camera.serial}: HFOV {image.fov_deg:g}° 超出无黑角上限 {limit:.3f}°，请先确认黑角"
    )
  return Crop(
    *(int(v[i]) for v in (left, top, widths, heights)), float(angles[i]), limit, corners
  )


def process(frame, camera: Camera, image: ImageSpec):
  import cv2

  if frame.dtype != np.uint8 or frame.shape != (camera.size, camera.size, CHANNELS):
    raise ValueError(f"{camera.serial}: unexpected input {frame.shape} {frame.dtype}")
  roi = plan(camera, image)
  view = frame[roi.y : roi.y + roi.height, roi.x : roi.x + roi.width]
  return cv2.resize(view, image.output_size, interpolation=cv2.INTER_AREA)

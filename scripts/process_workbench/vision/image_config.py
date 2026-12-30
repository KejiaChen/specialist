"""Image contracts shared by reconstruction, the desktop and portable exports."""

import math
from dataclasses import asdict, dataclass

WRIST = "observation.images.wrist"
CHANNELS = 3
STATE_HZ = 100
VIDEO_HZ = 30
TRAINING_FPS = (VIDEO_HZ, 15, 10, 5)
OPENPI_INPUT_SIZE = (224, 224)
LENS_SIZE = 2880
FRAME_FORMAT = "x3_tcp_frames_v1"
POSE_FRAME = "reconstruction_world"


@dataclass(frozen=True)
class ImageFormat:
  size: int
  native: int = LENS_SIZE

  @property
  def version(self):
    return f"specialist_{self.size}_v1"

  @property
  def shape(self):
    return [self.size, self.size, CHANNELS]

  @property
  def scale(self):
    return self.native // self.size

  @property
  def label(self):
    return f"{self.size}×{self.size}"


LEGACY = ImageFormat(360)
CURRENT = ImageFormat(720)
ONLINE = ImageFormat(960, 1920)
SD57_MODE = "x3-sd57-v1"
SD57 = ImageFormat(ONLINE.size)
FORMATS = (LEGACY, CURRENT, ONLINE)


def image_format(info, *, packaged=True):
  video = info["features"][WRIST]
  for fmt in FORMATS:
    if (
      video["shape"] == fmt.shape
      and (not packaged or info.get("meta_format") == fmt.version)
      and info.get("frame_format") == FRAME_FORMAT
      and info.get("pose_frame") == POSE_FRAME
      and info["fps"] == VIDEO_HZ
      and video.get("info", {}).get("video.fps", VIDEO_HZ) == VIDEO_HZ
    ):
      return fmt
  raise ValueError("母集格式版本、图像形状或帧率不匹配，请检查 config/info.json")


VERSION = 1
REAR = "rear"
PROJECTION = "fisheye"
CENTER = "optical_center"
DEFAULT_FOV = 130.0
MAX_ANGLE = 180.0
HFOV_LIMIT_DIGITS = 2
ANGLE_TOLERANCE = 0.40  # degrees, integer ROI at 360/720
CROP_CACHE = 512
PIXEL_TOLERANCE = 1e-5
ENCODER_ALIGNMENT = 2


@dataclass(frozen=True)
class ImageSpec:
  fov_deg: float = DEFAULT_FOV
  projection: str = PROJECTION
  crop_center: str = CENTER
  offset_x: float = 0.0
  offset_y: float = 0.0
  output_size: tuple = OPENPI_INPUT_SIZE
  allow_black_corners: bool = False

  @classmethod
  def from_config(cls, data):
    # Earlier checkpoints lack only the optional export decision.
    if not isinstance(data, dict):
      raise ValueError("Invalid image configuration")
    config = dict(data)
    config.setdefault("allow_black_corners", cls.allow_black_corners)
    if config.keys() != cls().config().keys():
      raise ValueError("Incomplete or unknown image settings")
    return cls(**config)

  def __post_init__(self):
    if type(self.allow_black_corners) is not bool:
      raise ValueError("allow_black_corners 必须是布尔值")
    if self.projection != PROJECTION or self.crop_center != CENTER:
      raise ValueError("Expected fisheye / optical_center")
    if (
      any(
        type(n) not in (float, int) or not math.isfinite(n)
        for n in (self.fov_deg, self.offset_x, self.offset_y)
      )
      or not 0 < self.fov_deg < MAX_ANGLE
    ):
      raise ValueError("Invalid HFOV or normalized offsets")
    if (
      not isinstance(self.output_size, (list, tuple))
      or len(self.output_size) != 2
      or any(
        type(n) is not int or n <= 0 or n % ENCODER_ALIGNMENT for n in self.output_size
      )
    ):
      raise ValueError("H.264 图像宽、高须为正偶数")
    object.__setattr__(self, "output_size", tuple(self.output_size))

  def config(self):
    return dict(asdict(self), output_size=list(self.output_size))

  @property
  def shape(self):
    w, h = self.output_size
    return [h, w, CHANNELS]

"""Read a Pi UZP1 zero.bin without the recorder, SDK or attached sensors."""

import json
import math
import struct
import zlib

import numpy as np

_HEADER = struct.Struct("<4sII")
_SHAPE = (480, 640, 3)  # Raw BGR uint8, in the order of the serials in the header.
_SIZE = math.prod(_SHAPE)
MODEL = "GSPS01"


def read_zero(path):
  """Return the zero metadata and writable raw_image arrays keyed by full serial."""
  with path.open("rb") as stream:
    header = stream.read(_HEADER.size)
    if len(header) != _HEADER.size:
      raise ValueError(f"{path} 空载参考头不完整")
    magic, length, checksum = _HEADER.unpack(header)
    if magic != b"UZP1" or not 0 < length <= 16384:
      raise ValueError(f"{path} 空载参考格式错误")
    size = length + 2 * _SIZE
    payload = stream.read(size + 1)
  if len(payload) != size or zlib.crc32(payload) != checksum:
    raise ValueError(f"{path} 空载参考长度或校验和错误")
  meta = json.loads(payload[:length])
  if (
    not isinstance(meta, dict)
    or not isinstance(meta.get("version"), str)
    or not meta["version"]
    or type(meta.get("stamp")) is not int
    or meta["stamp"] <= 0
    or not isinstance(meta.get("serials"), list)
    or len(meta["serials"]) != 2
    or not all(
      isinstance(s, str)
      and s.startswith(MODEL)
      and len(s) == 14
      and s.isascii()
      and s.isalnum()
      for s in meta["serials"]
    )
    or len({s[-4:] for s in meta["serials"]}) != 2
  ):
    raise ValueError(f"{path} 空载参考版本、时间或设备序列号无效")
  images = np.frombuffer(payload, np.uint8, offset=length).reshape(2, *_SHAPE)
  return meta, dict(zip(meta["serials"], images.copy(), strict=True))


def load_reference(folder, sensor):
  """Return the SDK sensor_type, serial number and raw BGR reference for one channel."""
  info = json.loads((folder / "xense.json").read_bytes())
  if not info["zero"]:
    raise ValueError(f"{folder} 没有采集时的空载参考")
  meta, images = read_zero(folder / "zero.bin")
  device = info["sensors"][sensor]
  serial = device["serial_number"]
  if (
    meta["version"] != info["zero_version"]
    or meta["stamp"] != info["zero_ns"]
    or device["model"] != MODEL
    or serial not in images
    or serial[-4:] != sensor
  ):
    raise ValueError(f"{folder} 零点或设备与 xense.json 不符")
  return device["model"], serial, images[serial]

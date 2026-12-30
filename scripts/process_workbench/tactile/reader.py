"""Read precomputed Xense arrays. Only NumPy is required, including in workers."""

import hashlib
import json
import re
from collections import OrderedDict
from pathlib import Path

import numpy as np

FILES = ("frames.npy", "center_pi_ns.npy", "values.npy")


def component(value):
  if not isinstance(value, str) or not re.fullmatch(
    r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*", value
  ):
    raise ValueError(f"非法名称 {value!r}，试次和传感器编号应使用带前导零的字符串")
  return value


def digest(path):
  checksum = hashlib.sha256()
  with path.open("rb") as stream:
    while data := stream.read(1024 * 1024):
      checksum.update(data)
  return checksum.hexdigest()


def manifest(root):
  return {
    name: sha
    for sha, name in (
      line.split("  ", 1) for line in (root / "SHA256SUMS").read_text().splitlines()
    )
  }


def load_arrays(path, verify=False):
  meta = json.loads((path / "meta.json").read_bytes())
  if meta["schema"] != 1:
    raise ValueError(f"{path} 特征格式不受支持")
  for name in FILES:
    if verify and digest(path / name) != meta["sha256"][name]:
      raise ValueError(f"{path / name} SHA-256 不符")
  frames, centers, values = [
    np.load(path / name, mmap_mode="r", allow_pickle=False) for name in FILES
  ]
  if (
    frames.dtype != np.int64
    or centers.dtype != np.int64
    or frames.shape != (len(values),)
    or centers.shape != frames.shape
    or not len(frames)
    or frames[0] < 0
    or np.any(np.diff(frames) <= 0)
    or np.any(np.diff(centers) <= 0)
    or list(values.shape) != meta["shape"]
    or str(values.dtype) != meta["dtype"]
  ):
    raise ValueError(f"{path} 索引、形状或类型不符")
  return meta, frames, centers, values


class TactileReader:
  """Read one or more features in chronological [time, sensor, ...] order."""

  def __init__(
    self,
    root,
    features,
    *,
    sensors=None,
    version="v1",
    cache=None,
    verify=False,
    max_streams=8,
  ):
    self.root = Path(root)
    self.cache = Path(cache) if cache else self.root / "tactile_features"
    info = json.loads((self.root / "config/info.json").read_bytes())
    self.sensors = tuple(info["online"]["sensors"] if sensors is None else sensors)
    if isinstance(features, str) or not features or not self.sensors or max_streams < 1:
      raise ValueError("请指定特征和传感器列表，max_streams 至少为 1")
    self.features = {
      component(f): component(features[f] if isinstance(features, dict) else version)
      for f in features
    }
    if len(self.features) != len(features) or len(set(self.sensors)) != len(
      self.sensors
    ):
      raise ValueError("特征或传感器重复")
    if not set(self.sensors) <= set(info["online"]["sensors"]):
      raise ValueError("传感器不属于该母集")
    self.sums = manifest(self.root)
    self.verify, self.max_streams = verify, max_streams
    self._streams = OrderedDict()
    self._specs = {}

  def __getstate__(self):
    # Never pickle a memory map into a DataLoader worker.
    return dict(self.__dict__, _streams=OrderedDict())

  def stream(self, trial, sensor):
    """Return (original frame IDs, Pi centers, {name: mmap}) for a single finger."""
    key = (component(trial), component(sensor))
    if sensor not in self.sensors:
      raise ValueError(f"未知传感器 {sensor}")
    if key in self._streams:
      self._streams.move_to_end(key)
      return self._streams[key]
    arrays = {}
    frames = centers = None
    for name, version in self.features.items():
      path = self.cache / name / version / trial / sensor
      meta, ids, ns, values = load_arrays(path, self.verify)
      if (
        (meta["trial"], meta["sensor"], meta["feature"], meta["version"])
        != (trial, sensor, name, version)
        or not meta["source"]
        or any(self.sums.get(k) != v for k, v in meta["source"].items())
      ):
        raise ValueError(f"{path} 与母集或指定版本不符")
      spec = (values.shape[1:], values.dtype, meta["fps"], meta["sdk"])
      if self._specs.setdefault(name, spec) != spec:
        raise ValueError(f"{path} 特征规格与其他试次或通道不一致")
      if arrays and (
        not np.array_equal(ids, frames) or not np.array_equal(ns, centers)
      ):
        raise ValueError(f"{path} 特征帧不一致，请使用相同采样率")
      frames, centers = ids, ns
      arrays[name] = values
    self._streams[key] = frames, centers, arrays
    if len(self._streams) > self.max_streams:
      self._streams.popitem(last=False)
    return self._streams[key]

  def read_at(self, trial, exposure_center_pi_ns, history_steps=1):
    """Select the last cached sample at or before a Pi timestamp for each finger."""
    row = {"trial": trial, "exposure_center_pi_ns": exposure_center_pi_ns}
    for sensor in self.sensors:
      ids, ns, _ = self.stream(trial, sensor)
      i = int(np.searchsorted(ns, exposure_center_pi_ns, side="right")) - 1
      row[f"tactile_valid_{sensor}"] = i >= 0
      if i >= 0:
        row[f"frame_{sensor}"], row[f"center_pi_ns_{sensor}"] = ids[i], ns[i]
    return self.read_row(row, history_steps)

  def read_row(self, row, history_steps=1):
    """Use exact Parquet matches. Missing prefixes are zero padded with valid=False."""
    if history_steps < 1:
      raise ValueError("history_steps 至少为 1")
    fingers = []
    for sensor in self.sensors:
      ids, ns, arrays = self.stream(row["trial"], sensor)
      pos = -1
      if row[f"tactile_valid_{sensor}"]:
        frame = row[f"frame_{sensor}"]
        pos = int(np.searchsorted(ids, frame))
        if (
          pos == len(ids)
          or ids[pos] != frame
          or ns[pos] != row[f"center_pi_ns_{sensor}"]
          or ns[pos] > row["exposure_center_pi_ns"]
        ):
          raise ValueError(
            f"{row['trial']}/{sensor} 帧 {frame} 缺失、错位或晚于视觉曝光"
          )
      indices = np.arange(pos - history_steps + 1, pos + 1)
      valid = indices >= 0
      take = indices.clip(min=0)
      item = {
        "valid": valid,
        "frame": np.where(valid, ids[take], -1),
        "center_pi_ns": np.where(valid, ns[take], -1),
      }
      for name, array in arrays.items():
        item[name] = array[take]
        item[name][~valid] = 0
      fingers.append(item)
    return {k: np.stack([f[k] for f in fingers], axis=1) for k in fingers[0]}

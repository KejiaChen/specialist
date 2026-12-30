"""Join each X3 exposure to the last valid in-window exposure of each finger."""

import csv

import numpy as np

MATCH_POLICY = "strict_causal"


def causal_columns(
  folder, sensors, exposures, window, center_add_ns, *, tactile_rows=None
):
  """All times are integer Pi nanoseconds. Preserve source frame IDs and visual rows."""
  start, stop = window["start_ns"], window["stop_ns"]
  if exposures.dtype.kind != "i" or np.any((exposures < start) | (exposures >= stop)):
    raise ValueError(f"{folder.name} X3 曝光中心不在采集窗口内或不是整数纳秒")
  if type(center_add_ns) is not int:
    raise ValueError("触觉曝光中心偏移必须为整数纳秒")
  columns = {}
  for sensor in sensors:
    path = folder / f"tactile_{sensor}" / "frames.csv"
    if tactile_rows is None:
      with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    else:
      rows = tactile_rows[sensor]
    centers = np.array([int(r["pi_ns"]) for r in rows], dtype=np.int64) + center_add_ns
    if any(int(r["frame"]) != i for i, r in enumerate(rows)) or np.any(
      np.diff(centers) <= 0
    ):
      raise ValueError(f"{path} 触觉帧号或时间顺序异常")
    usable = np.array(
      [int(r["error"]) == 0 and int(r["bytes"]) > 0 for r in rows], dtype=bool
    )
    ids = np.flatnonzero(usable & (centers >= start) & (centers < stop))
    if not len(ids):
      raise ValueError(f"{path} 采集窗口内无有效触觉帧")
    pos = np.searchsorted(centers[ids], exposures, side="right") - 1
    valid = pos >= 0
    # Keep a missing prefix nullable. Never use -1 as an index into a later frame.
    frames = ids[pos.clip(min=0)]
    columns[f"frame_{sensor}"] = np.ma.array(frames, mask=~valid)
    columns[f"center_pi_ns_{sensor}"] = np.ma.array(centers[frames], mask=~valid)
    columns[f"tactile_valid_{sensor}"] = valid
  return columns

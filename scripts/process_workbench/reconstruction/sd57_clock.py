"""Desktop SD57 clock fit. One monotonic session, one independent start per clip."""

import csv
import math
from bisect import bisect_left, bisect_right
from typing import NamedTuple

import numpy as np

from ..ingestion.online_archive import require


def rows(path, fields):
  with path.open(newline="", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    require(set(fields.split()) <= set(reader.fieldnames or ()), f"缺少列 {path}")
    for row in reader:
      require(None not in row and None not in row.values(), f"无效记录 {path}")
      yield row


class Query(NamedTuple):
  cam: int
  tx: int
  rx: int

  @property
  def offset_ns(self):
    return (self.tx + self.rx) // 2 - self.cam * 1_000_000


def low_rtt(path):
  prev, last = None, 0
  for row in rows(path, "camera_ms pi_tx_ns pi_rx_ns"):
    q = Query(int(row["camera_ms"]), int(row["pi_tx_ns"]), int(row["pi_rx_ns"]))
    require(last <= q.tx <= q.rx, "树莓派时钟倒退")
    last = q.rx
    if q.cam <= 0 or not 0 < q.rx - q.tx <= 5_000_000:
      continue
    if prev:
      dt = q.cam - prev.cam
      limit = (q.rx - q.tx + prev.rx - prev.tx) // 2 + 2_000_000 + dt * 1000
      require(dt > 0 and abs(q.offset_ns - prev.offset_ns) <= limit, "X3 媒体时钟跳变")
    yield q
    prev = q


class MediaClock:
  """Local least squares on camera ms vs Pi offset ns, without extrapolation."""

  def __init__(self, queries):
    require(len(queries) >= 7, "批次媒体时钟采样不足")
    self.initial_offset_ns = queries[len(queries) // 2].offset_ns
    self.x, self.sums = [], [(0, 0, 0, 0)]
    for query in queries:
      x, y = query.cam, query.offset_ns
      self.x.append(x)
      a, b, c, d = self.sums[-1]
      self.sums.append((a + x, b + y, c + x * x, d + x * y))
    self.errors = []
    for q in queries:
      pred = self.pi(q.cam * 1000, omit=q)
      if pred is not None:
        self.errors.append((q.tx, abs(pred - (q.tx + q.rx) // 2) / 1e6))

  def pi(self, us, *, omit=None):
    t = us / 1000
    x = self.x
    lo, hi = bisect_left(x, t - 30000), bisect_right(x, t + 30000)
    n = hi - lo - int(omit is not None)
    if n < 6:
      return None
    first = lo + int(omit is not None and x[lo] == t)
    last = hi - 1 - int(omit is not None and x[hi - 1] == t)
    if x[last] - x[first] < 2000 or not x[first] <= t <= x[last]:
      return None
    j = bisect_left(x, t, lo, hi)
    if (omit or x[j] != t) and x[j + int(omit is not None)] - x[j - 1] > 15000:
      return None
    a, b, c, d = self.sums[lo]
    p, q, r, s = self.sums[hi]
    sx, sy, sxx, sxy = p - a, q - b, r - c, s - d
    if omit:
      m, y = omit.cam, omit.offset_ns
      sx, sy, sxx, sxy = sx - m, sy - y, sxx - m * m, sxy - m * y
    slope = (n * sxy - sx * sy) / (n * sxx - sx * sx)
    return us * 1000 + round(sy / n + slope * (t - sx / n))

  def anchor(self, cue, first, start, stop):
    errors = sorted(v for t, v in self.errors if start <= t < stop)
    require(len(errors) >= 6, "时钟验证点不足")
    p95 = errors[math.ceil(len(errors) * 0.95) - 1]
    require(p95 <= 3, "时钟验证残差过大")
    t0, exposure = first
    require(0 < exposure < 0.1, "首帧曝光时长异常")
    wanted = cue["audio_zero_pi_ns"] + round(exposure * 5e8)
    offset = round((wanted - self.initial_offset_ns) / 1000) - t0
    for _ in range(3):
      host = self.pi(t0 + offset)
      require(host is not None, "媒体时钟未覆盖首帧")
      offset += round((wanted - host) / 1000)
    check = self.pi(t0 + offset)
    require(
      check is not None and abs(check - wanted) <= 100000, "开始音与媒体时钟不一致"
    )
    return dict(
      cue,
      holdout_n=len(errors),
      holdout_p95_ms=p95,
      reference="audio_with_media_clock",
      sd_to_camera_us=offset,
      video_zero_pi_ns=cue["audio_zero_pi_ns"],
    )


def onset(v, expected_ms=None):
  # Locate sustained 350 ms bursts, allowing the last tone to be cut short.
  if expected_ms is None:
    require(len(v) > 950, "Short recording")
    scores = np.convolve(v, np.ones(300) / 300, "valid")
    j = int(np.argmax(np.minimum(scores[:-600], scores[600:])))
    start = max(0, j - 140)
    end = min(len(v), j + 520)
  else:
    start = max(0, round(expected_ms) - 120)
    end = min(len(v), round(expected_ms) + 420)
  part = v[start:end]
  require(len(part) > 120, "Cue outside video")
  level = float(np.percentile(part, 80))
  floor = float(np.median(v))
  require(level > max(0.0005, 4 * floor), "No distinct cue in X3 audio")
  above = (part > level * 0.38).astype(float)
  hits = np.flatnonzero(np.convolve(above, np.ones(100), "valid") >= 90)
  require(len(hits) > 0, "No sustained cue")
  pos = int(hits[0] + np.argmax(above[hits[0] : hits[0] + 20])) + start
  if expected_ms is not None:
    require(abs(pos - expected_ms) < 100, "Ambiguous audio cue")
  return pos + 5, round(level / max(1e-8, floor), 2)

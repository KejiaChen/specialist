"""Read-only optical and timing checks on one local UMI online clip, before reconstruction."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from specialist_dataset.fiducials import TAG_FAMILY

from specialist.vi_ba.tag_detection import detect_all_tags


def rows(path):
  with path.open(encoding="utf-8-sig", newline="") as f:
    return list(csv.DictReader(f))


def check(ok, message):
  if not ok:
    raise ValueError(message)


def probe(clip):
  window = json.loads((clip / "window.json").read_bytes())
  check(window["ok"], "试次未通过采集校验")
  x3 = clip / "x3"
  span = window["streams"]["x3"]
  first, last = span["first_frame"], span["last_frame"]
  frames = rows(x3 / "frames.csv")
  pairs = rows(x3 / "video_imu.csv")
  imu = rows(x3 / "imu_aligned.csv")
  check(
    len(pairs) == last - first + 1 == span["frames"]
    and 0 <= first <= last < len(frames),
    "X3 有效帧区间或 IMU 对应行数不符",
  )
  times = np.array([int(i["pi_ns"]) for i in imu], dtype=np.int64)
  check(
    np.all(np.diff(times) > 0)
    and all(int(row["index"]) == i for i, row in enumerate(imu)),
    "IMU 时间戳或编号不连续",
  )
  active = (times >= window["start_ns"]) & (times < window["stop_ns"])
  check(int(active.sum()) == window["sd_imu"]["window_samples"], "IMU 有效样本数不符")
  prev = window["start_ns"] - 1
  deltas = []
  for i, row in enumerate(pairs, first):
    t, j = int(row["exposure_center_pi_ns"]), int(row["sd_index"])
    check(
      int(row["frame"]) == i
      and prev < t < window["stop_ns"]
      and 0 <= j < len(imu)
      and int(row["imu_pi_ns"]) == times[j],
      f"视觉帧 {i} 的 IMU 对应关系异常",
    )
    deltas.append(abs(t - int(times[j])) / 1e6)
    prev = t

  tags = [Counter(), Counter()]
  video = x3 / "video.h264"
  reader = cv2.VideoCapture(str(video))
  offset = 0
  try:
    for i, row in enumerate(frames):
      ok, image = reader.read()
      check(
        ok
        and image.shape == (1920, 3840, 3)
        and int(row["frame"]) == i
        and int(row["offset"]) == offset,
        f"视频第 {i} 帧解码、尺寸或索引异常",
      )
      offset += int(row["bytes"])
      if first <= i <= last and (i - first) % 10 == 0:
        for counts, lens in zip(tags, np.hsplit(image, 2), strict=True):
          counts.update(
            int(tag.tag_id)
            for tag in detect_all_tags([cv2.cvtColor(lens, cv2.COLOR_BGR2GRAY)])[0]
          )
    check(
      not reader.read()[0] and video.stat().st_size == offset, "视频与帧索引长度不符"
    )
  finally:
    reader.release()

  tactile = {}
  for sid in ("tactile_0013", "tactile_0014"):
    index = rows(clip / sid / "frames.csv")
    with (clip / sid / "samples.mjpg").open("rb") as stream:
      for i, row in enumerate(index):
        check(
          i == int(row["frame"]) and stream.tell() == int(row["offset"]),
          f"{sid} 第 {i} 帧索引不符",
        )
        data = np.frombuffer(stream.read(int(row["bytes"])), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        check(
          image is not None and image.shape == (480, 640, 3), f"{sid} 第 {i} 帧解码异常"
        )
      check(not stream.read(1), f"{sid} 数据超出索引")
    tactile[sid] = dict(decoded=len(index), valid=window["streams"][sid]["frames"])
  return dict(
    clip=str(clip),
    x3_decoded=len(frames),
    valid_range=[first, last],
    valid_frames=len(pairs),
    imu_valid=int(active.sum()),
    max_imu_delta_ms=max(deltas),
    tactile=tactile,
    sampled_frames=len(range(first, last + 1, 10)),
    tag_family=TAG_FAMILY,
    tag_counts_by_image_half=tags,
    note="左右半幅按画面顺序列出。仅验证解码、时间索引与标记检测，未验证镜头参数、IMU 标定或轨迹精度。",
  )


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("clip", type=Path, help="包含 window.json 的单条在线试次目录")
  print(json.dumps(probe(parser.parse_args().clip), ensure_ascii=False, indent=2))

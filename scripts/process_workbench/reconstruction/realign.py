"""Verify locally recomputed SD57 windows against retained, immutable UMI media."""

import os
import re
import stat

from ..ingestion import online_archive as a

KIND = "local_realign_v1"
MEDIA = re.compile(
  r"[0-9]{3}/(?:x3/VID_[0-9]{8}_[0-9]{6}_(?:00|10)_[0-9]+\.insv|tactile_001[34]/samples\.mjpg)"
)


def snapshot(raw, sources, common):
  """Only these media may point at the same clip in the two retained input trees."""
  entries = {}
  device = a.plain(raw, folder=True).stat().st_dev

  def walk(folder):
    for path in folder.iterdir():
      key = common.safe_path(path.relative_to(raw).as_posix())
      info = path.lstat()
      a.require(info.st_dev == device, f"批次跨存储卷 {path}")
      if stat.S_ISDIR(info.st_mode):
        walk(path)
        continue
      if stat.S_ISLNK(info.st_mode):
        a.require(MEDIA.fullmatch(key) and key in sources, f"不允许链接 {path}")
        expected = sources[key]
        a.require(
          os.readlink(path) == os.path.relpath(expected, path.parent),
          f"原片指向错误 {path}",
        )
        info = a.plain(expected).stat()
        a.require(info.st_dev == device, f"原片跨存储卷 {path}")
      else:
        common.plain(path, False)
      entries[key] = (info.st_size, info.st_ino, info.st_mtime_ns, info.st_ctime_ns)

  walk(raw)
  return entries


def media_sources(ds, raw, record, key, common):
  name = raw.name
  m = record["manifest"]
  files = m["files"]
  result = record["alignment"]
  a.require(
    m["version"] == 1
    and m["summary"]["batch"] == name
    and common.validate_files(files) == m["bytes"]
    and key
    == dict(
      kind=KIND,
      files_hash=common.digest(files),
      recordings_hash=result["recordings_hash"],
    ),
    "重对齐清单不一致",
  )
  # A local derivation is not a new device transfer or an authorization to clean up.
  original = a.receipt(ds / "data", name, common)
  review = a.plain(ds / "review" / f"{name}.json")
  a.require(
    original["receipt"]["manifest"] == record["source_manifest"]
    and common.sha(review) == record["review_sha256"],
    "原始回传清单已变化",
  )
  original_files = original["manifest"]["files"]
  extra = a.read(review)["files"]
  common.validate_files(extra)
  sources = {}
  for k, row in files.items():
    if MEDIA.fullmatch(k):
      area = "data/raw" if k in original_files else "review"
      a.require(
        row == (original_files if k in original_files else extra).get(k),
        f"原片记录不匹配 {k}",
      )
      sources[k] = ds / area / name / k
  return sources


def verify_files(raw, record, sources, before, common, progress):
  name = raw.name
  m = record["manifest"]
  files = m["files"]
  result = record["alignment"]
  # The native alignment validator rehashes every lens in the report. Do not
  # read those huge files twice. Other files are hashed here, including MJPEG.
  lenses = set()
  for clip in record["recordings"]["recordings"]:
    a.require(
      clip.get("mode") == "x3-sd57-v1" and len(clip["lenses"]) == 2, "仅支持双镜头 SD57"
    )
    for lens in clip["lenses"]:
      k = f"{clip['clip']}/x3/{lens['path']}"
      a.require(
        k in sources and files[k] == dict(bytes=lens["bytes"], sha256=lens["sha256"]),
        f"镜头清单不一致 {k}",
      )
      lenses.add(k)
  for k, item in a.trial_files(
    files,
    result["episodes"],
    name,
    "校验本地重对齐数据",
    progress,
    ids=m["summary"].get("accepted_ids"),
  ):
    a.require(
      before[k][0] == item["bytes"]
      and (k in lenses or common.sha(raw / k) == item["sha256"]),
      f"文件已改变 {k}",
    )

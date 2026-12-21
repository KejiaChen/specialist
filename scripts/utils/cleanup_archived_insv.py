"""Remove verified local source copies of X3 pairs after publishing their trial folders."""

import argparse
import hashlib
import re
import stat
import sys
from pathlib import Path

HOME_ROOT = Path("/home/umi")
DATA_UUID = "bd261add-2cbf-47e8-9592-bd5aca3d1314"
DATA_ROOT = Path("/media/umi") / DATA_UUID
VIDEO = re.compile(r"VID_[0-9]{8}_[0-9]{6}_00_[0-9]+\.insv", re.IGNORECASE)
TRIAL = re.compile(r"(?:trial|trail)_[0-9]{6}_[0-9]+", re.IGNORECASE)


def local_volumes():
  # The home filesystem and this specific data disk are the only eligible devices.
  volumes = {HOME_ROOT: HOME_ROOT.parent.stat().st_dev}
  device = Path("/dev/disk/by-uuid") / DATA_UUID
  if (
    device.exists()
    and DATA_ROOT.is_mount()
    and DATA_ROOT.stat().st_dev == device.stat().st_rdev
  ):
    volumes[DATA_ROOT] = device.stat().st_rdev
  return volumes


def eligible(path, volumes):
  return any(
    path.is_relative_to(root) and path.stat().st_dev == device
    for root, device in volumes.items()
  )


def signature(path):
  info = path.lstat()
  if not stat.S_ISREG(info.st_mode) or not info.st_size:
    raise ValueError(f"需要非空普通文件：{path}")
  return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


class VerifiedFiles:
  """Reuse SHA-256 within one job, while pinning every verified path to its file."""

  def __init__(self):
    self.paths = {}
    self.hashes = {}

  def pin(self, path):
    current = signature(path)
    if self.paths.setdefault(path, current) != current:
      raise ValueError(f"校验期间文件发生变化：{path}")
    return current

  def checksum(self, path):
    current = self.pin(path)
    if current not in self.hashes:
      with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").digest()
      self.pin(path)
      self.hashes[current] = checksum
    return self.hashes[current]

  def recheck(self, path):
    if path.parent.resolve() != path.parent or signature(path) != self.paths[path]:
      raise ValueError(f"校验后路径或文件发生变化：{path}")


def verify_trial(folder, sources, volumes, verified):
  if folder.resolve(strict=True) != folder or not eligible(folder, volumes):
    raise ValueError(f"归档试次目录必须位于本地文件系统：{folder}")
  videos = sorted(p for p in folder.iterdir() if p.suffix.lower() == ".insv")
  if len(videos) != 2:
    raise ValueError(f"归档应有两个镜头：{folder}")
  front, rear = videos
  if not VIDEO.fullmatch(front.name) or front.name.replace("_00_", "_10_") != rear.name:
    raise ValueError(f"归档双镜头名称不匹配：{folder}")
  remove = {}
  for archived in videos:
    if not eligible(archived, volumes) or archived.is_mount():
      raise ValueError(f"归档镜头不在本地文件系统：{archived}")
    checksum = verified.checksum(archived)
    for directory in sources:
      if directory.samefile(folder):
        continue
      candidate = directory / archived.name
      if candidate.is_symlink() or not candidate.exists():
        continue
      if not eligible(candidate, volumes) or candidate.is_mount():
        continue
      if verified.checksum(candidate) != checksum:
        raise ValueError(f"同名原片与归档内容不同，整批暂存原片保留：{candidate}")
      remove[candidate] = archived
  return remove


def cleanup(
  dataset, date, trials, directories, volumes, *, verified=None, progress=None
):
  if not re.fullmatch(r"[0-9]{6}", date) or any(
    not re.fullmatch(r"[0-9]{3}", n) for n in trials
  ):
    raise ValueError("需要六位归档日期和三位试次号")
  root = dataset.resolve(strict=True) / "single/raw/x3"
  sources = set()
  for directory in directories:
    directory = directory.resolve(strict=True)
    if not directory.is_dir():
      raise ValueError(f"原片位置应为目录：{directory}")
    if eligible(directory, volumes) and not any(
      TRIAL.fullmatch(p) for p in directory.parts
    ):
      sources.add(directory)
    else:
      print(f"保留受保护来源：{directory}")
  if verified is None:
    verified = VerifiedFiles()
  removals = {}
  for i, n in enumerate(trials):
    if progress:
      progress("整批校验", n, i, len(trials))
    removals[n] = verify_trial(root / f"trial_{date}_{n}", sources, volumes, verified)

  # All archive files (including Vicon for workbench jobs) and all cleanup
  # candidates must still be intact before the first source can be unlinked.
  for path in verified.paths:
    verified.recheck(path)

  count = 0
  for i, (n, files) in enumerate(removals.items()):
    if progress:
      progress("统一清理", n, i, len(removals))
    for path, archived in files.items():
      verified.recheck(archived)
      verified.recheck(path)
      path.unlink()
      print(f"已清理本地 INSV：{path}")
      count += 1
  if progress:
    progress("统一清理", "", len(removals), len(removals))
  return count


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--dataset", type=Path, required=True)
  parser.add_argument("--date", required=True, help="归档目录日期 YYMMDD")
  parser.add_argument("--trials", nargs="+", required=True)
  parser.add_argument(
    "--source-dirs",
    type=Path,
    nargs="+",
    required=True,
    help="本批原片直接所在目录，可同时给出 home、2T 暂存目录和 SD 卡来源",
  )
  args = parser.parse_args()
  try:
    count = cleanup(
      args.dataset, args.date, args.trials, args.source_dirs, local_volumes()
    )
    print(f"已检查 {len(args.trials)} 个归档试次，清理 {count} 个本地 INSV。")
  except (OSError, ValueError) as exc:
    sys.exit(str(exc))

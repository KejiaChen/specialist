"""Local verification receipts. Reconstruction and mother exports may reuse verified reads."""

import os
import time
from pathlib import Path


class VerifiedFiles:
  """Bind a verified file snapshot to one directory and its exact validation inputs."""

  def __init__(self, folder, record, common):
    self.unchanged = False
    self.common = common
    self.folder = folder
    cache = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
    self.path = (
      cache
      / "specialist"
      / "online-verification"
      / (common.digest(str(folder)) + ".json")
    )
    info = folder.stat()
    # Bump version when the archive validation rules change.
    self.identity = common.digest([1, str(folder), info.st_dev, info.st_ino, record])

  def previous(self):
    try:
      entry = self.common.load(self.path)
      files = entry["files"]
      if isinstance(files, dict) and entry["checksum"] == self.common.digest(
        [self.identity, files]
      ):
        return files
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
      pass
    return None

  def save(self, files):
    if self.unchanged:
      return
    try:
      self.common.save(
        self.path,
        dict(files=files, checksum=self.common.digest([self.identity, files])),
      )
    except OSError:
      # A missing or unwritable user cache must never prevent a full verification.
      pass

  def reuse(self, before, expected, progress):
    previous = self.previous()
    if previous is None or previous.keys() != before.keys():
      return False
    changed = [k for k, info in before.items() if previous[k] != list(info)]
    if not changed:
      self.unchanged = True
      progress("复用已核验记录", self.folder.name, len(before), len(before))
      return True
    # Limit progress events even when many small files changed.
    next_update = 0
    for i, k in enumerate(changed):
      now = time.monotonic()
      if now >= next_update:
        progress("复核变动文件", f"{self.folder.name} · {k}", i, len(changed))
        next_update = now + 0.25
      if self.common.sha(self.folder / k) != expected[k]:
        raise ValueError(f"文件 SHA-256 不符：{k}")
    progress("复核变动文件", self.folder.name, len(changed), len(changed))
    return True

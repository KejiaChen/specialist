"""Local cache for expensive reads of unchanged X3 source files."""

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Callable


def identity(path: Path) -> tuple[int, ...]:
  st = path.stat()
  return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def cached_read(
  path: Path, kind: str, compute: Callable[[], str], *, refresh=False
) -> str:
  """A cache miss or an unwritable cache must not prevent processing."""
  before = identity(path)
  key = hashlib.sha256(repr((kind, str(path.resolve()), before)).encode()).hexdigest()
  root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
  target = root / "specialist" / "x3" / key[:2] / key
  if not refresh:
    try:
      value, checksum = json.loads(target.read_text())
      if (
        isinstance(value, str)
        and hashlib.sha256((key + value).encode()).hexdigest() == checksum
      ):
        return value
    except ValueError, TypeError, OSError:
      pass
  value = compute()
  if identity(path) != before:
    raise ValueError(f"读取过程中原片已变更：{path}")
  try:
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=target.parent, delete=False) as f:
      json.dump([value, hashlib.sha256((key + value).encode()).hexdigest()], f)
    Path(f.name).replace(target)
  except OSError:
    pass
  return value


def raw_sha256(path: Path, *, refresh=False) -> str:
  def digest():
    with path.open("rb") as f:
      return hashlib.file_digest(f, "sha256").hexdigest()

  return cached_read(path, "sha256", digest, refresh=refresh)


if __name__ == "__main__":
  import sys

  for source in map(Path, sys.argv[1:]):
    print(f"{raw_sha256(source, refresh=True)}  {source}")

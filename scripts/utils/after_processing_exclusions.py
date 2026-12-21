"""Trial IDs omitted at dataset export time, managed at the task root."""

import csv
import fcntl
import os
import re
import tempfile
from pathlib import Path

MANIFEST = "excluded_trials_after_processing.csv"


def check_trial(value):
  if not re.fullmatch(r"[0-9]{3}", value or ""):
    raise ValueError(f"{MANIFEST} 中的试次号必须为三位数字：{value!r}")
  return value


def read_exclusions(dataset):
  path = dataset / MANIFEST
  try:
    stream = path.open(encoding="utf-8-sig", newline="")
  except FileNotFoundError:
    return set()
  with stream:
    reader = csv.DictReader(stream)
    if reader.fieldnames != ["trial"]:
      raise ValueError(f"排除表应仅含 trial 列：{path}")
    trials = set()
    for row in reader:
      if None in row:
        raise ValueError(f"排除表第 {reader.line_num} 行有多余字段：{path}")
      trials.add(check_trial(row["trial"]))
    return trials


def update_exclusions(dataset, trials, *, exclude):
  selected = {check_trial(n) for n in trials}
  path = dataset / MANIFEST
  # The directory lock remains stable when writers atomically replace the CSV.
  fd = os.open(dataset, os.O_RDONLY)
  try:
    fcntl.flock(fd, fcntl.LOCK_EX)
    current = read_exclusions(dataset)
    updated = current | selected if exclude else current - selected
    if updated == current:
      return
    with tempfile.NamedTemporaryFile(
      dir=dataset, mode="w", encoding="utf-8", newline="", delete=False
    ) as stream:
      tmp = Path(stream.name)
      try:
        writer = csv.writer(stream)
        writer.writerow(["trial"])
        writer.writerows((n,) for n in sorted(updated))
        stream.flush()
        os.fsync(stream.fileno())
        tmp.chmod(
          path.stat().st_mode & 0o777
          if path.exists()
          else dataset.stat().st_mode & 0o666
        )
        tmp.replace(path)
      finally:
        tmp.unlink(missing_ok=True)
  finally:
    os.close(fd)

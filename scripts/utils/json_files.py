"""Publish JSON files with an atomic replacement."""

import json
import os


def write_json(path, data):
  tmp = path.with_suffix(".tmp")
  with tmp.open("w", encoding="utf-8") as out:
    json.dump(data, out, ensure_ascii=False, indent=2, allow_nan=False)
    out.write("\n")
    out.flush()
    os.fsync(out.fileno())
  tmp.replace(path)

"""Stage and verify a new calibrated Meta beside a read-only predecessor."""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from ..core.paths import WORKSPACE
from ..training import export
from ..vision.image_config import ImageSpec, image_format
from .camera_profiles import profiles
from .package import bundle


def check(root):
  subprocess.run(
    ["sha256sum", "--strict", "--quiet", "-c", "SHA256SUMS"], cwd=root, check=True
  )


def upgrade(source, target, report, workspace):
  if os.path.lexists(target) or source.parent != target.parent:
    raise ValueError("Expected a new sibling directory")
  check(source)
  info, eps = export.load_source(source)
  if sum(ep["length"] for ep in eps) != info["total_frames"]:
    raise ValueError("Invalid frame count")
  with report.open() as stream:
    rows = {r["trial"]: r for r in csv.DictReader(stream)}
  fmt = image_format(info, packaged=False)
  info["camera_profiles"] = profiles(rows, eps, fmt.size)
  info["meta_format"] = fmt.version
  export.calibrated_video.preflight(info, eps, ImageSpec())
  with tempfile.TemporaryDirectory(dir=target.parent, prefix=".upgrade_") as temp:
    stage = Path(temp) / "snapshot"
    shutil.copytree(source / "config", stage / "config")
    (stage / "config/info.json").write_text(
      json.dumps(info, indent=2, ensure_ascii=False)
    )
    for ep in eps:
      for old, new in zip(
        export.paths(source, info, ep["episode_index"]),
        export.paths(stage, info, ep["episode_index"]),
        strict=True,
      ):
        new.parent.mkdir(parents=True, exist_ok=True)
        new.hardlink_to(old)
    bundle(stage, source / "tools/deco_template.yaml", workspace)
    check(stage)
    # Prove portability on one train and one validation episode before publication.
    sample = Path(temp) / "probe"
    sample.mkdir()
    shutil.copytree(stage / "tools", sample / "tools")
    shutil.copytree(stage / "config", sample / "config")
    minimum = (
      export.recipe_yaml.load()["horizon"] + export.recipe_yaml.load()["history_steps"]
    )
    chosen = [next(e for e in eps if e["split"] == "train" and e["length"] >= minimum)]
    val = next((e for e in eps if e["split"] == "val" and e["length"] >= minimum), None)
    picks = chosen + ([val] if val else [])
    for i, ep in enumerate(picks):
      old, video = export.paths(stage, info, ep["episode_index"])
      new, clip = export.paths(sample, info, i)
      new.parent.mkdir(parents=True, exist_ok=True)
      clip.parent.mkdir(parents=True, exist_ok=True)
      table = export.pq.read_table(old)
      key = "episode_index"
      table = table.set_column(
        table.schema.get_field_index(key),
        key,
        export.pa.array([i] * len(table), type=table[key].type),
      )
      export.pq.write_table(table, new)
      clip.hardlink_to(video)
    (sample / "config/episodes.jsonl").write_text(
      "".join(json.dumps(dict(e, episode_index=i)) + "\n" for i, e in enumerate(picks))
    )
    (sample / "config/info.json").write_text(
      json.dumps(dict(info, total_episodes=len(picks)))
    )
    subprocess.run(
      [
        sys.executable,
        "tools/export.py",
        "--config",
        str(stage / "example.yaml"),
        "--output",
        "../probe_output",
      ],
      cwd=sample,
      env=dict(os.environ, PYTHONPATH="", PYTHONDONTWRITEBYTECODE="1"),
      check=True,
    )
    check(source)
    if os.path.lexists(target):
      raise FileExistsError(target)
    stage.rename(target)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  for key in ("source", "target", "report"):
    parser.add_argument(key, type=Path)
  args = parser.parse_args()
  upgrade(
    args.source.resolve(),
    args.target.absolute(),
    args.report,
    WORKSPACE,
  )

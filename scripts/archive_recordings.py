"""Archive one recorder/X3 batch using the same checks and lock as the desktop."""

import argparse
import csv
import sys
import tempfile
from pathlib import Path

if not __package__:
  sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.process_workbench.core.jobs import DEFAULT, location, lock, validate
from scripts.process_workbench.ingestion.offline_archive import archive, inspect
from scripts.utils.archive_exclusions import RECORDER_ROOT
from scripts.utils.cleanup_archived_insv import eligible, local_volumes


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--dataset", type=Path, required=True)
  parser.add_argument("--source", type=Path, help="recorder 任务目录")
  parser.add_argument("--stem", default="")
  parser.add_argument("--x3-only", action="store_true", help="仅归档 X3 双镜头")
  parser.add_argument("--date", required=True, help="YYYYMMDD")
  parser.add_argument("--trials", nargs="+", required=True)
  parser.add_argument("--source-dirs", nargs="*", type=Path, default=[])
  parser.add_argument(
    "--mapping", type=Path, help="人工确认的 trial,x3_front,recording 映射"
  )
  args = parser.parse_args()
  ds = args.dataset.resolve()
  cfg = dict(
    DEFAULT,
    recorder=str((RECORDER_ROOT / args.source).resolve()) if args.source else "",
    x3_only=args.x3_only,
    sources=[str(d.resolve()) for d in args.source_dirs],
    stem=args.stem,
    date=args.date,
    trials=",".join(args.trials),
    mapping=str(args.mapping.resolve()) if args.mapping else "",
  )
  try:
    validate(cfg)
    if not eligible(ds if ds.exists() else ds.parent, local_volumes()):
      raise ValueError("目标数据集须位于本机 home 或已挂载的 2T 数据盘")
    with lock(ds):
      report = Path(tempfile.mkdtemp(prefix="archive_", dir=location(ds)))
      print(f"归档预检报告 {report}", flush=True)
      rows, problems, marks = inspect(ds, cfg, report)
      if problems:
        raise ValueError("\n".join(problems))
      archive(
        ds,
        cfg,
        rows,
        marks,
        lambda phase, n, i, total: print(f"{phase} {n}  {i}/{total}", flush=True),
      )
  except (ValueError, OSError, csv.Error) as exc:
    parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
  main()

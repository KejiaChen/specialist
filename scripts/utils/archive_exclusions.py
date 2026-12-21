"""Archive the recorder's exclusion list and print the retained Specialist trial numbers."""

import argparse
import csv
import fcntl
import filecmp
import io
import os
import re
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path

RECORDER_ROOT = Path("/home/umi/vicon-recorder/recordings")
MANIFEST = "excluded_recordings.csv"


def excluded_names(data):
  reader = csv.DictReader(
    io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True
  )
  if reader.fieldnames != ["recording", "recording_date", "recording_no"]:
    raise ValueError(f"{MANIFEST} 表头与 recorder 格式不符")
  names = {}
  for row in reader:
    name, day, number = (row[k] for k in reader.fieldnames)
    if (
      not name
      or Path(name).name != name
      or not name.endswith(".csv")
      or not re.fullmatch(r"[0-9]{8}", day or "")
      or not re.fullmatch(r"[0-9]{3}", number or "")
      or None in row
    ):
      raise ValueError(f"{MANIFEST} 第 {reader.line_num} 行无效")
    key = day, number
    if name in names and names[name] != key:
      raise ValueError(f"{name} 的排除记录冲突")
    names[name] = key
  return names


def apply_manifest(dataset, source, data, date, excluded):
  raw = dataset / "single/raw"
  vicon = raw / "vicon"
  x3 = raw / "x3"
  for directory in (vicon, x3):
    if directory.resolve() != directory:
      raise ValueError(f"归档目录经过符号链接：{directory}")
  if source.is_relative_to(dataset) or dataset.is_relative_to(source):
    raise ValueError("recorder 来源目录与任务归档目录须各自独立")

  # Check every mapping before changing the archive. A renamed Vicon CSV must
  # still match the original recording, including after a numbering shift.
  removals = []
  for trial, name in excluded.items():
    suffix = f"{date[2:]}_{trial}"
    csvs = list(vicon.glob(f"*_{suffix}.csv"))
    if len(csvs) > 1:
      raise ValueError(f"试次 {trial} 有多份 Vicon 归档")
    if csvs:
      archived = csvs[0]
      if (
        archived.is_symlink()
        or not archived.is_file()
        or not filecmp.cmp(source / name, archived, shallow=False)
      ):
        raise ValueError(f"归档 {archived} 与 recorder 文件 {name} 不匹配")
      removals.append(archived)
    folder = x3 / f"trial_{suffix}"
    if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
      raise ValueError(f"X3 归档路径异常：{folder}")
    if folder.is_dir():
      removals.append(folder)

  manifest = dataset / MANIFEST
  if not manifest.is_file() or manifest.is_symlink() or manifest.read_bytes() != data:
    with tempfile.NamedTemporaryFile(dir=dataset, delete=False) as tmp:
      path = Path(tmp.name)
      try:
        tmp.write(data)
        tmp.flush()
        shutil.copymode(source / MANIFEST, path)
        os.replace(path, manifest)
      finally:
        path.unlink(missing_ok=True)
  for path in removals:
    if path.is_dir():
      shutil.rmtree(path)
    else:
      path.unlink()
    print(f"已删除归档 {path}", file=sys.stderr)


def run(args):
  dataset = args.dataset.resolve(strict=True)
  numbers = args.recording_nos if args.recording_nos is not None else args.trials
  if (
    len(numbers) != len(args.trials)
    or any(not re.fullmatch(r"[0-9]{3}", n) for n in [*numbers, *args.trials])
    or len(set(numbers)) != len(numbers)
    or len(set(args.trials)) != len(args.trials)
  ):
    raise ValueError("归档试次与 recorder 段号须一一对应，使用三位数字")
  if not args.stem or Path(args.stem).name != args.stem:
    raise ValueError("stem 必须是录制文件名中段号之前的部分")
  if not re.fullmatch(r"[0-9]{8}", args.date):
    raise ValueError("日期应为 YYYYMMDD")
  datetime.strptime(args.date, "%Y%m%d")
  source = (RECORDER_ROOT / args.source).resolve(strict=True) if args.source else None
  if args.action == "apply" and source is None:
    raise ValueError("apply 需要 --source 指定 recorder 任务目录")

  fd = os.open(dataset, os.O_RDONLY | os.O_DIRECTORY)
  try:
    fcntl.flock(fd, fcntl.LOCK_EX if args.action == "apply" else fcntl.LOCK_SH)
    data = ((source if args.action == "apply" else dataset) / MANIFEST).read_bytes()
    names = excluded_names(data)
    excluded = {}
    for trial, number in zip(args.trials, numbers, strict=True):
      name = f"{args.stem}_{number}.csv"
      if name in names:
        if names[name] != (args.date, number):
          raise ValueError(f"清单中的日期或段号与 {name} 不符")
        excluded[trial] = name
    if args.action == "apply":
      apply_manifest(dataset, source, data, args.date, excluded)
      print(
        f"已归档 {dataset / MANIFEST}，本批排除 {', '.join(excluded) or '0 条'}",
        file=sys.stderr,
      )
    return [trial for trial in args.trials if trial not in excluded]
  finally:
    os.close(fd)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("action", choices=("apply", "kept"))
  parser.add_argument("--dataset", required=True, type=Path)
  parser.add_argument(
    "--source", type=Path, help=f"recorder 任务绝对路径或相对 {RECORDER_ROOT} 的路径"
  )
  parser.add_argument("--stem", required=True, help="原录制名去掉末尾 _NNN.csv")
  parser.add_argument("--date", required=True, help="录制日期 YYYYMMDD")
  parser.add_argument("--trials", required=True, nargs="+", help="已确认的归档试次号")
  parser.add_argument(
    "--recording-nos", nargs="+", help="对应的 recorder 原始段号，默认与归档试次号一致"
  )
  try:
    print(" ".join(run(parser.parse_args())))
  except (OSError, ValueError, csv.Error) as exc:
    parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
  main()

"""Plan and publish one explicitly scoped single-X3/Tracker batch."""

import csv
import filecmp
import hashlib
import os
import re
import shutil
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from scripts.utils.archive_exclusions import MANIFEST, apply_manifest, excluded_names
from scripts.utils.cleanup_archived_insv import (
  VerifiedFiles,
  cleanup,
  eligible,
  local_volumes,
  signature,
)

VIDEO = re.compile(r"VID_(\d{8})_\d{6}_(00|10)_(\d+)\.insv")
FIELDS = ("trial", "x3_front", "recording")


def trial_numbers(value):
  result = set()
  for part in value.replace("，", ",").split(",") if value.strip() else []:
    bounds = part.strip().split("-")
    if len(bounds) > 2 or not all(re.fullmatch(r"[0-9]{1,3}", n) for n in bounds):
      raise ValueError("试次范围示例：001-030,035")
    first, last = int(bounds[0]), int(bounds[-1])
    if not 1 <= first <= last:
      raise ValueError("试次范围应从 001 开始并按升序填写")
    result.update(f"{i:03}" for i in range(first, last + 1))
  return result


def safe_dir(path):
  if path != path.resolve():
    raise ValueError(f"归档路径经过符号链接：{path}")
  return path


def write_csv(path, rows, fields=FIELDS):
  with path.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)


def checked_mapping(path, *, x3_only=False):
  with path.open(encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    if reader.fieldnames != list(FIELDS):
      raise ValueError("映射 CSV 表头应为 trial,x3_front,recording")
    rows = list(reader)
  for key in FIELDS[:2] if x3_only else FIELDS:
    if len({r[key] for r in rows}) != len(rows):
      raise ValueError(f"映射 CSV 的 {key} 列有重复")
  if not rows or any(not re.fullmatch(r"[0-9]{3}", r["trial"] or "") for r in rows):
    raise ValueError("映射 CSV 应逐行填写三位试次号")
  return {r["trial"]: r for r in rows}


def raw_paths(ds, day, n):
  raw = safe_dir(ds / "single/raw")
  return safe_dir(raw / "x3" / f"trial_{day[2:]}_{n}"), safe_dir(raw / "vicon")


def recorder_source(ds, path):
  source = Path(path).resolve(strict=True)
  if source.is_relative_to(ds) or ds.is_relative_to(source):
    raise ValueError("recorder 来源与任务归档目录须独立，请选择 Vicon 原始录制任务目录")
  return source


def recorder_details(ds, path):
  """Read the recording day and available prefixes from a task or legacy day folder."""
  source = recorder_source(ds, path)
  stems = sorted(
    {
      f.stem.rsplit("_", 1)[0]
      for f in source.glob("*_[0-9][0-9][0-9].csv")
      if f.is_file()
    }
  )
  if not stems:
    raise ValueError("请选择直接包含 Vicon 录制文件（*_NNN.csv）的任务目录")
  day = next(
    (
      p.name.replace("-", "")
      for p in (source, source.parent)
      if re.fullmatch(r"\d{4}-\d\d-\d\d", p.name)
    ),
    "",
  )
  task = re.fullmatch(r".+_(\d{4})_(\d{4})_\d{2,}", source.name)
  if task:
    task_day = task[1] + task[2]
    if day and task_day != day:
      raise ValueError("Vicon 任务名与所在目录的录制日期不一致")
    day = task_day
  if not day:
    # Legacy files include YYMMDD immediately before the trial number.
    dates = {stem.rsplit("_", 1)[-1] for stem in stems}
    if len(dates) == 1 and re.fullmatch(r"\d{6}", next(iter(dates))):
      day = "20" + dates.pop()
  try:
    datetime.strptime(day, "%Y%m%d")
  except ValueError as exc:
    raise ValueError("无法识别录制日期，请选择 YYYY-MM-DD 下的 Vicon 任务目录") from exc
  return day, stems


def recorder_inventory(ds, cfg):
  if cfg.get("x3_only"):
    manifest = ds / MANIFEST
    return {}, [], manifest.read_bytes() if manifest.is_file() else None
  source = recorder_source(ds, cfg["recorder"])
  day, stem = cfg["date"], cfg["stem"]
  for component in (source.name, source.parent.name):
    if (
      re.fullmatch(r"\d{4}-\d\d-\d\d", component) and component.replace("-", "") != day
    ):
      raise ValueError(f"recorder 目录日期 {component} 与录制日期 {day} 不符")
  rec_pattern = re.compile(re.escape(stem) + r"_([0-9]{3})\.csv")
  pending = [
    p.name for p in source.glob("*.csv.pending") if rec_pattern.fullmatch(p.name[:-8])
  ]
  records = {
    m[1]: p for p in source.glob("*.csv") if (m := rec_pattern.fullmatch(p.name))
  }
  marks = (source / MANIFEST).read_bytes()
  return records, pending, marks


def inspect(ds, cfg, report):
  """No writes to raw inputs. Collect all conflicting rows before allowing archive."""
  day, stem = cfg["date"], cfg["stem"]
  records, pending, marks = recorder_inventory(ds, cfg)
  paired = not cfg.get("x3_only")
  rec_pattern = re.compile(re.escape(stem) + r"_([0-9]{3})\.csv")
  excluded = excluded_names(marks) if marks is not None else {}
  manual = (
    checked_mapping(Path(cfg["mapping"]), x3_only=not paired) if cfg["mapping"] else {}
  )
  selected = trial_numbers(cfg["trials"])
  if manual and selected and manual.keys() != selected:
    raise ValueError("映射 CSV 必须覆盖所选范围的每一条试次")
  dirs = [Path(p).resolve(strict=True) for p in cfg["sources"]]
  if any(not d.is_dir() for d in dirs):
    raise ValueError("X3 来源必须为原片所在目录")
  raw = safe_dir(ds / "single/raw/x3")
  stored = {}
  for folder in raw.glob(f"trial_{day[2:]}_[0-9][0-9][0-9]"):
    safe_dir(folder)
    stored[folder.name[-3:]] = folder
  candidates = defaultdict(list)
  numbered = defaultdict(set)
  for directory in dict.fromkeys([*dirs, *stored.values()]):
    for path in directory.iterdir():
      m = VIDEO.fullmatch(path.name)
      if not m or m[1] != day:
        continue
      name = path.name.replace("_10_", "_00_") if m[2] == "10" else path.name
      numbered[f"{int(m[3]):03}"].add(name)
      candidates[name].append(path)
  if not paired:
    # An existing trial folder records the assigned ID even if the camera counter differs.
    for trial, folder in stored.items():
      for front_path in folder.glob(f"VID_{day}_*_00_*.insv"):
        match = VIDEO.fullmatch(front_path.name)
        if match:
          original_no = f"{int(match[3]):03}"
          if original_no != trial:
            numbered[original_no].discard(front_path.name)
            numbered[trial].add(front_path.name)
    numbered = defaultdict(set, {n: names for n, names in numbered.items() if names})
  numbers = sorted(
    selected or manual.keys() or (records.keys() | numbered.keys() | stored.keys())
  )
  problems = [f"仍在录制：{name}" for name in pending]
  if manual and not selected:
    missing = set(p.name for p in records.values()) - {
      r["recording"] for r in manual.values()
    }
    if missing:
      problems.append("人工映射遗漏 recorder 文件：" + ", ".join(sorted(missing)))
  if not numbers:
    problems.append("没有找到本批试次，请检查日期、录制名前缀及来源目录")
  rows = []
  previous_map = ds / "single/workbench/archived_mapping.csv"
  previous = checked_mapping(previous_map) if previous_map.exists() else {}
  last_front = ""
  for n in numbers:
    recording = manual[n]["recording"] if manual else f"{stem}_{n}.csv"
    if not paired:
      recording = (manual[n]["recording"] if manual else "") or previous.get(n, {}).get(
        "recording", ""
      )
    name_match = rec_pattern.fullmatch(recording or "")
    rec_no = name_match[1] if name_match else ""
    names = sorted(numbered[n])
    front = manual[n]["x3_front"] if manual else (names[0] if len(names) == 1 else "")
    # An excluded take may have been removed from the canonical archive.
    if (
      not front
      and not names
      and recording in excluded
      and previous.get(n, {}).get("recording") == recording
    ):
      front = previous[n]["x3_front"]
    row = dict(
      trial=n, recording=recording, x3_front=front, excluded=recording in excluded
    )
    rows.append(row)
    errors = []
    if not re.fullmatch(r"[0-9]{3}", n) or n == "000":
      errors.append("归档试次编号须在 001 到 999 之间，请人工核对映射")
    if not paired and not recording and (day, n) in excluded.values():
      errors.append("现有排除表含同编号录制，请在人工映射中核对并填写原录制名")
    if paired and (not name_match or rec_no not in records):
      errors.append(f"缺少本任务 Vicon 文件 {recording}")
    if paired and recording in excluded and excluded[recording] != (day, rec_no):
      errors.append("排除表的日期或段号不符")
    video = VIDEO.fullmatch(front or "")
    if not video or (video[1], video[2]) != (day, "00"):
      errors.append("X3 主镜头缺失或不唯一：" + ", ".join(names))
    else:
      folder, vcdir = raw_paths(ds, day, n)
      if not manual and last_front and front <= last_front:
        errors.append("X3 拍摄顺序与段号不一致，请人工核对映射")
      last_front = front
      rear = front.replace("_00_", "_10_")
      archived = sorted(p.name for p in folder.glob("*.insv"))
      if archived and set(archived) - {front, rear}:
        errors.append("目标试次已有其他 X3 文件：" + ", ".join(archived))
      for filename, key in ((front, "front"), (rear, "rear")):
        paths = list(dict.fromkeys(p for p in candidates[front] if p.name == filename))
        if any(p.parent in stored.values() and p.parent != folder for p in paths):
          errors.append(f"{filename} 已归档到另一个试次")
        if not paths and not row["excluded"]:
          errors.append(f"缺少镜头 {filename}")
        elif paths:
          if any(
            p.is_symlink() or not p.is_file() or not p.stat().st_size for p in paths
          ):
            errors.append(f"空文件或链接：{filename}")
          elif any(
            not (paths[0].samefile(p) or filecmp.cmp(paths[0], p, shallow=False))
            for p in paths[1:]
          ):
            errors.append(f"同名原片内容冲突：{paths}")
          row[key] = str(paths[0])
      matches = list(vcdir.glob(f"*_{day[2:]}_{n}.csv")) if paired else []
      if len(matches) > 1:
        errors.append("目标目录已有多份同编号 Vicon")
      if rec_no in records:
        orig = records[rec_no]
        if not orig.is_file() or orig.is_symlink() or not orig.stat().st_size:
          errors.append(f"无效录制：{orig}")
        elif matches and (
          matches[0].is_symlink() or not filecmp.cmp(orig, matches[0], shallow=False)
        ):
          errors.append(f"已有 Vicon {matches[0].name} 与 {recording} 内容不符")
      if paired:
        row["vicon_name"] = (
          matches[0].name
          if matches
          else f"{stem.removesuffix('_' + day[2:])}_{day[2:]}_{n}.csv"
        )
      row["archived"] = (
        not errors
        and not row["excluded"]
        and (not paired or len(matches) == 1)
        and set(archived) == {front, rear}
      )
      row["already_removed"] = row["excluded"] and not folder.exists() and not matches
    row["issue"] = "；".join(errors)
    if errors:
      problems.append(f"{n}  {row['issue']}")
  capacity = []
  if not problems:
    try:
      capacity = check_space(ds, cfg, rows, marks)
    except ValueError as exc:
      problems.append(str(exc))
  if problems and numbers:
    problems.append(
      f"所选范围 {numbers[0]}–{numbers[-1]}（{len(numbers)} 条）整批暂停。处理上述问题后重新检查。"
    )
  write_csv(report / "mapping.csv", rows)
  write_csv(report / "preflight.csv", rows, (*FIELDS, "excluded", "issue"))
  (report / "preflight.txt").write_text(
    "\n".join(problems or ["通过", *capacity]), encoding="utf-8"
  )
  return rows, problems, marks


def trial_files(ds, cfg, row):
  folder, vcdir = raw_paths(ds, cfg["date"], row["trial"])
  for key in ("front", "rear"):
    src = Path(row[key])
    yield src, folder / src.name
  if not cfg.get("x3_only"):
    yield Path(cfg["recorder"]).resolve() / row["recording"], vcdir / row["vicon_name"]


def check_space(ds, cfg, rows, marks):
  # The temporary copy becomes the final file via hard link. Count its payload
  # once. Budget neither reclaimed exclusions nor future staging deletions.
  destinations = {}
  for row in rows:
    if not row["excluded"]:
      for src, dst in trial_files(ds, cfg, row):
        if not dst.exists():
          destinations[dst] = src.stat().st_size
  manifest = ds / MANIFEST
  if marks is not None and (
    manifest.is_symlink() or not manifest.is_file() or manifest.read_bytes() != marks
  ):
    destinations[manifest] = len(marks)
  disks = {ds.stat().st_dev: [ds, 0]}
  for path, size in destinations.items():
    parent = path.parent
    while not parent.exists():
      parent = parent.parent
    disk = disks.setdefault(parent.stat().st_dev, [parent, 0])
    block = os.statvfs(parent).f_frsize or 1
    disk[1] += ((size + block - 1) // block) * block
  messages = []
  for parent, needed in disks.values():
    free = shutil.disk_usage(parent).free
    msg = f"{parent} 本批需新增 {needed:,} 字节，可用 {free:,} 字节"
    if needed > free:
      raise ValueError(f"目标盘剩余空间不足：{msg}")
    messages.append(msg)
  return messages


def publish_copy(src, dst, verified):
  if dst.is_symlink():
    raise ValueError(f"归档路径是符号链接：{dst}")
  if dst.exists():
    if verified.checksum(src) == verified.checksum(dst):
      return
    raise ValueError(f"同名归档内容冲突：{dst}")
  dst.parent.mkdir(parents=True, exist_ok=True)
  original = verified.pin(src)
  checksum = hashlib.sha256()
  with tempfile.NamedTemporaryFile(dir=dst.parent, delete=False) as f:
    temp = Path(f.name)
  try:
    with src.open("rb") as source, temp.open("wb") as dest:
      while chunk := source.read(1024 * 1024):
        dest.write(chunk)
        checksum.update(chunk)
      dest.flush()
      os.fsync(dest.fileno())
    verified.pin(src)
    copied_signature = signature(temp)
    with temp.open("rb") as copied:
      if hashlib.file_digest(copied, "sha256").digest() != checksum.digest():
        raise ValueError(f"复制校验失败：{src}")
    os.link(temp, dst)
    if verified.pin(dst) != copied_signature:
      raise ValueError(f"复制校验期间归档发生变化：{dst}")
    verified.hashes[original] = checksum.digest()
    verified.hashes[copied_signature] = checksum.digest()
  finally:
    temp.unlink(missing_ok=True)


def archive(ds, cfg, rows, marks, progress):
  volumes = local_volumes()
  if not eligible(ds, volumes):
    raise ValueError("目标数据集须位于本机 home 或已挂载的 2T 数据盘")
  for message in check_space(ds, cfg, rows, marks):
    print(message, flush=True)
  verified = VerifiedFiles()
  if cfg.get("x3_only"):
    local = ds / MANIFEST
    if (local.read_bytes() if local.exists() else None) != marks:
      raise ValueError("预检后归档排除表已更新，请重新检查")
    if marks is not None:
      verified.checksum(local)
  else:
    source = Path(cfg["recorder"]).resolve(strict=True)
    if verified.checksum(source / MANIFEST) != hashlib.sha256(marks).digest():
      raise ValueError("预检后采集排除表已更新，请重新检查")
    originals = {r["trial"]: r["recording"] for r in rows if r["excluded"]}
    # Preserve confirmed assignments before removing excluded archive entries.
    path = ds / "single/workbench/archived_mapping.csv"
    remembered = checked_mapping(path) if path.exists() else {}
    remembered.update({r["trial"]: r for r in rows})
    write_csv(path.with_suffix(".tmp"), remembered.values())
    path.with_suffix(".tmp").replace(path)
    apply_manifest(ds, source, marks, cfg["date"], originals)
    if verified.checksum(ds / MANIFEST) != verified.checksum(source / MANIFEST):
      raise ValueError("归档排除表与采集排除表不一致")
  retained = [row for row in rows if not row["excluded"]]
  for i, row in enumerate(retained):
    progress("归档", row["trial"], i, len(retained))
    for src, dst in trial_files(ds, cfg, row):
      publish_copy(src, dst, verified)
    row["archived"] = True

  # A downloaded INSV pair may still be covered by the Pi transfer receipt.
  if cfg.get("devices", {}).get("x3") == "pi":
    return
  trials = [row["trial"] for row in retained]
  dirs = {Path(p).resolve() for p in cfg["sources"]}
  cleanup(
    ds, cfg["date"][2:], trials, dirs, volumes, verified=verified, progress=progress
  )

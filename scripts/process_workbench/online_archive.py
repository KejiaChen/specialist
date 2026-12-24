"""Local and wired UMI transfers. Only the workbench worker writes or removes batch data."""

import csv
import json
import os
import re
import shutil
import sys
import tempfile
from datetime import datetime
from functools import cache
from pathlib import Path

from scripts.process_workbench.workbench_archive import safe_dir
from scripts.utils.cleanup_archived_insv import eligible, local_volumes

DEFAULT_SOURCE = Path.home() / "下载/data"
BATCH = re.compile(r"live_(\d{8})_\d{6}_\d{6}")
INDEX = "single/workbench/online.json"
RAW = "single/raw/online"


@cache
def tools():
  # Import from the installed tool bundle only, never from a selected data directory.
  tools = Path.home() / "tools/UMI_Tools/app"
  if not (tools / "recording_archive.py").is_file():
    raise ValueError(f"缺少 UMI 回传校验工具：{tools}")
  sys.path.insert(0, str(tools))
  try:
    import archive_common as common
    import transfer_data
    from recording_archive import summarize
  finally:
    sys.path.pop(0)
  return common, summarize, transfer_data


def validators():
  return tools()[:2]


def require(ok, message):
  if not ok:
    raise ValueError(message)


def plain(path, *, folder=False):
  require(path.resolve(strict=True) == path, f"不允许链接：{path}")
  require(
    path.is_dir() if folder else path.is_file() and path.stat().st_nlink == 1,
    f"文件类型或链接数量不符：{path}",
  )
  return path


def read(path):
  return json.loads(plain(path).read_bytes())


def batch_date(root, name):
  require(BATCH.fullmatch(name), "请选择 live_ 开头的正式回传批次")
  return recording_date(root / "raw" / name)


def recording_date(raw):
  match = BATCH.fullmatch(raw.name)
  require(match, "请选择 live_ 开头的正式回传批次")
  started = datetime.fromisoformat(read(raw / "session.json")["started_local"])
  day = started.strftime("%Y%m%d")
  require(started.tzinfo and match[1] == day, "采集时间缺少时区或与批次名不符")
  return day


def validate_config(cfg):
  require(BATCH.fullmatch(cfg["batch"]), "在线来源批次名无效")
  if cfg.get("pi"):
    require(
      cfg.get("x3_only")
      and cfg["sources"] == []
      and cfg["date"] == cfg["batch"].split("_")[1]
      and type(cfg["pi_count"]) is int
      and 0 < cfg["pi_count"] <= 999
      and isinstance(cfg["pi"], dict)
      and type(cfg["pi"].get("trial")) is bool,
      "树莓派批次、连接或采集日期无效",
    )
    return
  require(
    cfg.get("x3_only")
    and len(cfg["sources"]) == 1
    and Path(cfg["sources"][0]).is_absolute(),
    "请选择一个本地在线数据根目录",
  )


def ledger(ds, day):
  path = ds / INDEX
  result = (
    read(path) if path.exists() else dict(version=1, date=day, rows=[], batches={})
  )
  require(result["version"] == 1 and result["date"] == day, "在线归档日期或版本不符")
  require(
    {r["batch"] for r in result["rows"]} == set(result["batches"]),
    "批次与试次映射不一致",
  )
  for i, row in enumerate(result["rows"], 1):
    require(
      row["trial"] == f"{i:03d}"
      and BATCH.fullmatch(row["batch"])
      and row["batch"] in result["batches"]
      and re.fullmatch(r"\d{3}", row["clip"]),
      "在线试次映射损坏，已停止追加",
    )
  return result


def receipt(root, name, common):
  logs = plain(root / "transfer_logs" / name, folder=True)
  for log in sorted(logs.iterdir(), reverse=True):
    if not re.fullmatch("[0-9a-f]{32}", log.name) or not (log / "result.json").exists():
      continue
    r = read(log / "receipt.json")
    ack = read(log / "result.json")
    m = read(log / "manifest.json")
    validate_receipt(name, common, r, ack, m, log.name)
    return dict(receipt=r, result=ack, manifest=m)
  raise ValueError("找不到已确认的完整回传回执，请先核实回传状态")


def validate_receipt(name, common, r, ack, m, token=None):
  require(
    r["verified"] is True
    and re.fullmatch("[0-9a-f]{32}", r["token"])
    and (token is None or r["token"] == token)
    and r["batch"] == ack["batch"] == m["summary"]["batch"] == name
    and ack["phase"] in ("CLEANED", "VERIFIED")
    and m["version"] in (1, 2)
    and r["manifest"] == common.digest(m)
    and common.validate_files(m["files"]) == m["bytes"] == r["bytes"]
    and r["file_count"] == len(m["files"])
    and common.digest(m["files"]) == r["files_hash"],
    "回传清单和回执不一致",
  )


def trial_files(files, total, batch, phase, progress):
  """Count each clip once, only after its last file has been processed."""
  require(type(total) is int and 1 <= total <= 999, "批次试次数无效")
  clips = {f"{i:03d}": [] for i in range(1, total + 1)}
  shared = []
  for key, item in files.items():
    prefix, sep, _ = key.partition("/")
    if sep and re.fullmatch(r"[0-9]{3}", prefix):
      require(prefix in clips, f"批次清单含多余试次：{prefix}")
      clips[prefix].append((key, item))
    else:
      shared.append((key, item))
  require(all(clips.values()), "批次清单缺少试次文件")
  if shared:
    progress(phase, f"{batch} · 批次信息", 0, total)
    yield from shared
  for done, (clip, entries) in enumerate(clips.items()):
    progress(phase, f"{batch} · 试次 {clip}", done, total)
    yield from entries
  progress(phase, batch, total, total)


def verify_raw(raw, files, common, progress, *, trials=None):
  before = common.tree(raw)
  require(before.keys() == files.keys(), f"原始文件列表不一致：{raw}")
  entries = (
    files.items()
    if trials is None
    else trial_files(files, trials, raw.name, "校验试次文件", progress)
  )
  for i, (key, item) in enumerate(entries):
    if trials is None and i % 20 == 0:
      progress("逐文件校验", raw.name, i, len(files))
    require(
      before[key][0] == item["bytes"] and common.sha(raw / key) == item["sha256"],
      f"文件长度或 SHA-256 不符：{key}",
    )
  require(common.tree(raw) == before, "校验时文件发生变化")
  return before


def verify_alignment(raw, m, r, expected, summarize):
  with tempfile.TemporaryDirectory() as tmp:
    # Recompute from the immutable raw files. Never regenerate a missing source report.
    summary = summarize(raw, Path(tmp), m["summary"])
    recordings = read(Path(tmp) / "recordings.json")
  require(
    all(r[k] == v for k, v in summary.items()) and expected == recordings,
    "对齐清单、有效时间窗或回执不一致",
  )
  return recordings


def clip_fields(name, clip):
  return dict(
    batch=name,
    clip=clip["clip"],
    start_ns=clip["start_ns"],
    stop_ns=clip["stop_ns"],
    frames=clip["cameras"]["x3"]["frames"],
    x3_front=f"{name}/{clip['clip']}",
  )


def source_removed(root, name):
  # A partial transfer, broken link or damaged report must still fail source checks.
  for part in ("raw", "aligned"):
    try:
      (root / part / name).lstat()
    except FileNotFoundError:
      continue
    return False
  return True


def check_mapping(index, name, clips):
  rows = [row for row in index["rows"] if row["batch"] == name]
  require(
    len(rows) == len(clips)
    and all(
      row["archived"] is True
      and all(row[k] == v for k, v in clip_fields(name, clip).items())
      for row, clip in zip(rows, clips, strict=True)
    ),
    "归档试次映射与对齐清单不一致",
  )


def inspect_archive(ds, index, progress, *, by_trial=False):
  """Verify all committed batches using only their archived files and metadata."""
  common, summarize = validators()
  base = plain(ds / RAW, folder=True)
  require(
    {p.name for p in base.glob("live_*")} == set(index["batches"]),
    "归档原始批次与任务索引不一致",
  )
  for name, key in index["batches"].items():
    try:
      raw = plain(base / name, folder=True)
      record = read(ds / "single/workbench/online_batches" / f"{name}.json")
      m, r = record["manifest"], record["receipt"]
      validate_receipt(name, common, r, record["result"], m)
      require(
        key == dict(files_hash=r["files_hash"], recordings_hash=r["recordings_hash"]),
        "归档索引与回执不一致",
      )
      verify_raw(
        raw, m["files"], common, progress, trials=r["episodes"] if by_trial else None
      )
      require(recording_date(raw) == index["date"], "归档采集日期不一致")
      report = verify_alignment(raw, m, r, record["recordings"], summarize)
      check_mapping(index, name, report["recordings"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
      raise ValueError(f"归档核验失败 · {name} · {exc}") from exc


def inspect_batch(ds, cfg, progress):
  validate_config(cfg)
  root, name, day = Path(cfg["sources"][0]), cfg["batch"], cfg["date"]
  plain(root, folder=True)
  require(
    not (root.is_relative_to(ds) or ds.is_relative_to(root)), "来源和归档任务目录须独立"
  )
  require(batch_date(root, name) == day, "不同采集日请新建任务")
  require(not (ds / "single/raw/x3").exists(), "不能向离线任务追加在线数据")
  common, summarize = validators()
  record = receipt(root, name, common)
  m, r = record["manifest"], record["receipt"]
  raw = root / "raw" / name
  snapshot = verify_raw(raw, m["files"], common, progress)
  report = plain(root / "aligned" / name / "recordings.json")
  require(common.sha(report) == r["recordings_hash"], "对齐清单与回执不一致")
  recordings = verify_alignment(raw, m, r, read(report), summarize)
  record["recordings"] = recordings
  index = ledger(ds, day)
  dst = safe_dir(ds / RAW / name)
  key = dict(files_hash=r["files_hash"], recordings_hash=r["recordings_hash"])
  known = index["batches"].get(name)
  unmapped = (
    {p.name for p in dst.parent.glob("live_*")} - set(index["batches"]) - {name}
  )
  require(
    not unmapped, f"存在未提交的在线批次，请先恢复映射或重试该批次：{sorted(unmapped)}"
  )
  if known:
    require(known == key, "同名批次内容冲突，已保留原归档")
    require(dst.is_dir(), "已归档的原始目录缺失")
  if dst.exists():
    verify_raw(dst, m["files"], common, progress)
  else:
    stage = safe_dir(dst.parent / (".incoming-" + name))
    partial = common.tree(stage) if stage.exists() else {}
    require(partial.keys() <= m["files"].keys(), "暂存目录含清单外文件")
    remaining = sum(
      item["bytes"]
      for k, item in m["files"].items()
      if k not in partial
      or partial[k][0] != item["bytes"]
      or common.sha(stage / k) != item["sha256"]
    )
    require(shutil.disk_usage(ds).free >= remaining + 128 * 1024**2, "归档盘空间不足")
  map_clips(index, name, key, recordings)
  return index, record, snapshot, not known


def map_clips(index, name, key, recordings):
  rows = index["rows"]
  known = index["batches"].get(name)
  require(known is None or known == key, "同名批次内容冲突，已保留原归档")
  clips = recordings["recordings"]
  if known:
    check_mapping(index, name, clips)
  else:
    require(len(rows) + len(clips) <= 999, "追加后超过 999 条，请另建同日任务")
    for c in clips:
      rows.append(
        dict(
          trial=f"{len(rows) + 1:03d}",
          **clip_fields(name, c),
          recording="",
          excluded=False,
          archived=False,
        )
      )
    index["batches"][name] = key


def save_batch(ds, cfg, index, record, snapshot, progress):
  common, _ = validators()
  name = cfg["batch"]
  src = Path(cfg["sources"][0]) / "raw" / name
  dst = safe_dir(ds / RAW / name)
  files = record["manifest"]["files"]
  dst.parent.mkdir(parents=True, exist_ok=True)
  if not dst.exists():
    staging = safe_dir(dst.parent / (".incoming-" + name))
    staging.mkdir(exist_ok=True)
    require(common.tree(staging).keys() <= files.keys(), "暂存目录含清单外文件")
    for i, (key, item) in enumerate(files.items()):
      path = staging / key
      if i % 10 == 0:
        progress("复制在线批次", name, i, len(files))
      if path.exists() and common.sha(path) == item["sha256"]:
        continue
      path.parent.mkdir(parents=True, exist_ok=True)
      if path.exists():
        plain(path).unlink()
      with (src / key).open("rb") as source, path.open("xb") as target:
        shutil.copyfileobj(source, target, 1024 * 1024)
        target.flush()
        os.fsync(target.fileno())
    verify_raw(staging, files, common, progress)
    require(not dst.exists(), "归档期间目标目录已出现")
    staging.rename(dst)
    common.sync_dir(dst.parent)
  require(common.tree(src) == snapshot, "原始文件在归档期间发生变化，请重新检查")
  commit_index(ds, cfg, index, record)


def commit_index(ds, cfg, index, record):
  common, _ = validators()
  name = cfg["batch"]
  files = record["manifest"]["files"]
  # A stop before the index commit leaves a fully verifiable batch for the next retry.
  meta = safe_dir(ds / "single/workbench/online_batches")
  meta.mkdir(exist_ok=True)
  meta_file = meta / f"{name}.json"
  if meta_file.exists():
    saved = read(meta_file)
    require(
      saved["manifest"]["files"] == files
      and saved["recordings"] == record["recordings"],
      "已归档元数据冲突，保留原文件",
    )
  else:
    common.save(meta_file, record)
    require(read(meta_file) == record, "归档元数据读回失败")
  for row in index["rows"]:
    row["archived"] = True
  if not (ds / INDEX).exists() or read(ds / INDEX) != index:
    common.save(ds / INDEX, index)
  require(ledger(ds, cfg["date"]) == index, "归档试次映射读回失败")


def cleanup(ds, cfg, expected, progress):
  """Recheck both independent copies after confirmation; never delete a whole data root."""
  name = cfg["batch"]
  root = Path(cfg["sources"][0])
  require(
    eligible(root, local_volumes()) and eligible(ds, local_volumes()),
    "只允许清理本机来源",
  )
  index, record, snapshot, new = inspect_batch(ds, cfg, progress)
  require(
    not new and expected == index["batches"][name], "归档或来源已改变，保留源文件"
  )
  common, _ = validators()
  saved = read(ds / "single/workbench/online_batches" / f"{name}.json")
  require(
    saved["manifest"]["files"] == record["manifest"]["files"]
    and saved["recordings"] == record["recordings"],
    "归档元数据不一致",
  )
  raw, aligned = root / "raw" / name, root / "aligned" / name
  report = aligned / "recordings.json"
  require(
    set(aligned.iterdir()) == {report}
    and common.sha(plain(report)) == expected["recordings_hash"],
    "对齐目录已变化，保留源文件",
  )
  require(common.tree(raw) == snapshot, "源文件已变化，保留源文件")
  # Only remove manifest entries. Unknown files, logs and other batches never get swept up.
  for key, attr in snapshot.items():
    file = plain(raw / key)
    st = file.stat()
    require(
      [st.st_size, st.st_ino, st.st_mtime_ns, st.st_ctime_ns] == attr,
      "清理期间源文件变化",
    )
    file.unlink()
  for parent in sorted(
    {p for k in snapshot for p in (raw / k).parents if p.is_relative_to(raw)},
    key=lambda p: len(p.parts),
    reverse=True,
  ):
    parent.rmdir()
  report.unlink()
  aligned.rmdir()


def execute(job, action):
  ds, cfg, s = job.ds, job.cfg, job.state
  name = cfg["batch"]
  if action == "clean_online":
    s.update(prepared=False)
    if cfg.get("pi"):
      from scripts.process_workbench.pi_transfer import clean_device

      return clean_device(job, s.pop("cleanup_key"))
    cleanup(ds, cfg, s.pop("cleanup_key"), job.progress)
    return f"已清理本地源批次 {name}，保留回传日志。点击「检查输入」可复核归档。"
  require(action in ("check", "archive"), "在线任务当前仅支持本地检查与归档")
  s.pop("cleanup_key", None)
  s.update(prepared=False, report=str(job.run))
  if action == "check":
    s.pop("checked_key", None)
  report = job.run / "preflight.txt"
  try:
    validate_config(cfg)
    index = ledger(ds, cfg["date"])
    s["rows"] = index["rows"]
    if (
      action == "check"
      and name in index["batches"]
      and (
        not s.get("pi_requested")
        if cfg.get("pi")
        else source_removed(Path(cfg["sources"][0]), name)
      )
    ):
      s["archived"] = False
      inspect_archive(ds, index, job.progress, by_trial=bool(cfg.get("pi")))
      s["archived"] = True
      msg = f"已核验归档 · {len(index['batches'])} 个批次，共 {len(index['rows'])} 条 · 无需重复归档"
      if cfg.get("pi"):
        from scripts.process_workbench.pi_transfer import journal

        if (journal(ds, name) / "cleanup_pending.json").exists():
          msg += " · 设备清理结果待核对，请勿重复清理"
    elif cfg.get("pi"):
      from scripts.process_workbench.pi_transfer import run

      msg = run(job, action, index)
    else:
      index, record, snapshot, new = inspect_batch(ds, cfg, job.progress)
      key = index["batches"][name]
      if action == "archive":
        require(s.get("checked_key") == key, "预检后数据发生变化，请重新检查")
        save_batch(ds, cfg, index, record, snapshot, job.progress)
        s.update(
          archived=True, cleanup_key=key, source_bytes=record["receipt"]["bytes"]
        )
      s.update(rows=index["rows"], prepared=action == "check", checked_key=key)
      label = "新增" if new else "重复，已核对"
      msg = f"{name} · {label} {record['receipt']['episodes']} 条 · 任务共 {len(index['rows'])} 条"
    report.write_text(msg + "\n", encoding="utf-8")
    with (job.run / "mapping.csv").open("w", encoding="utf-8-sig", newline="") as f:
      writer = csv.DictWriter(
        f, fieldnames=["trial", "batch", "clip", "frames", "start_ns", "stop_ns"]
      )
      writer.writeheader()
      writer.writerows({k: row[k] for k in writer.fieldnames} for row in index["rows"])
    return ("归档完成 · " if action == "archive" else "预检通过 · ") + msg
  except Exception as exc:
    report.write_text(str(exc), encoding="utf-8")
    raise

"""Local and wired UMI transfers. Only the workbench worker writes or removes batch data."""

import csv
import inspect
import json
import os
import re
import shutil
import sys
import tempfile
from datetime import datetime
from functools import cache, partial
from pathlib import Path

from scripts.process_workbench.core import devices as capture
from scripts.process_workbench.ingestion.offline_archive import safe_dir
from scripts.process_workbench.ingestion.verification import VerifiedFiles
from scripts.process_workbench.vision.image_config import SD57_MODE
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


def validate_capture(cfg, raw):
  if "devices" not in cfg and not cfg.get("aligned_origin"):
    return
  sd = read(raw / "session.json").get("mode") == SD57_MODE
  if sd != capture.continuous(cfg):
    mode = "离线保存（5.7K 卡录）" if sd else "通过树莓派保存（USB 视频）"
    raise ValueError(f"录制方式不符，请将 X3 选择为「{mode}」")


def validate_config(cfg):
  capture.validate(cfg)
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


def trial_files(files, total, batch, phase, progress, *, ids=None):
  """Count each clip once, only after its last file has been processed."""
  require(type(total) is int and 1 <= total <= 999, "批次试次数无效")
  if ids is None:
    ids = list(range(1, total + 1))
  require(
    isinstance(ids, list)
    and len(ids) == total
    and all(type(i) is int and 1 <= i <= 999 for i in ids)
    and ids == sorted(set(ids)),
    "通过验收的试次编号无效",
  )
  clips = {f"{i:03d}": [] for i in ids}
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


def verify_raw(raw, files, common, progress, *, trials=None, ids=None):
  before = common.tree(raw)
  require(before.keys() == files.keys(), f"原始文件列表不一致：{raw}")
  verify_entries(raw, files, common, progress, before, trials, ids)
  require(common.tree(raw) == before, "校验时文件发生变化")
  return before


def verify_entries(raw, files, common, progress, before, trials, ids):
  entries = (
    files.items()
    if trials is None
    else trial_files(files, trials, raw.name, "校验试次文件", progress, ids=ids)
  )
  for i, (key, item) in enumerate(entries):
    if trials is None and i % 20 == 0:
      progress("逐文件校验", raw.name, i, len(files))
    require(
      before[key][0] == item["bytes"] and common.sha(raw / key) == item["sha256"],
      f"文件长度或 SHA-256 不符：{key}",
    )


def verify_alignment(raw, m, r, expected, summarize, progress=None):
  with tempfile.TemporaryDirectory() as tmp:
    # Recompute from the immutable raw files. Never regenerate a missing source report.
    options = {}
    if progress and "progress" in inspect.signature(summarize).parameters:
      options["progress"] = progress
    summary = summarize(raw, Path(tmp), m["summary"], **options)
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


def inspect_archive(ds, index, progress, *, by_trial=False, reuse=False):
  """Return verified source hashes. Checks and cleanup always use the full scan."""
  from ..reconstruction import realign as local

  common, summarize = validators()
  base = plain(ds / RAW, folder=True)
  batches = index["batches"]
  require(
    {p.name for p in base.glob("live_*")} == set(batches),
    "归档原始批次与任务索引不一致",
  )
  verified = {}
  for pos, (name, key) in enumerate(batches.items()):
    try:
      if reuse:
        progress("核对归档批次", name, pos, len(batches))
      raw = plain(base / name, folder=True)
      record = read(ds / "single/workbench/online_batches" / f"{name}.json")
      m = record["manifest"]
      files = m["files"]
      require(recording_date(raw) == index["date"], "归档采集日期不一致")
      linked = key.get("kind") == local.KIND
      if linked:
        require(record.get("kind") == key["kind"], "本地重对齐任务类型不符")
        r = record["alignment"]
        sources = local.media_sources(ds, raw, record, key, common)
        scan = partial(local.snapshot, raw, sources, common)
      else:
        scan = partial(common.tree, raw)
        r = record["receipt"]
        validate_receipt(name, common, r, record["result"], m)
        require(
          key == dict(files_hash=r["files_hash"], recordings_hash=r["recordings_hash"]),
          "归档索引与回执不一致",
        )

      cache = VerifiedFiles(raw, record, common)
      before = scan()
      require(before.keys() == files.keys(), f"原始文件列表不一致：{raw}")
      report = record["recordings"]
      if not (
        reuse
        and cache.reuse(before, {k: v["sha256"] for k, v in files.items()}, progress)
      ):
        if linked:
          local.verify_files(raw, record, sources, before, common, progress)
        else:
          verify_entries(
            raw,
            files,
            common,
            progress,
            before,
            trials=r["episodes"] if by_trial or reuse else None,
            ids=m["summary"].get("accepted_ids"),
          )
        phase = "核验镜头、IMU 和逐帧配对"
        progress(phase, name, 0, r["episodes"])
        verify_alignment(raw, m, r, report, summarize, progress)
        progress(phase, name, r["episodes"], r["episodes"])
      check_mapping(index, name, report["recordings"])
      require(scan() == before, "复核期间数据发生变化")
      cache.save(before)
      verified.update({raw / k: item["sha256"] for k, item in files.items()})
    except (OSError, ValueError, KeyError, TypeError) as exc:
      raise ValueError(f"归档核验失败 · {name} · {exc}") from exc
  return verified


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
  validate_capture(cfg, raw)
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
  verified = None
  if dst.exists():
    verified = verify_raw(dst, m["files"], common, progress)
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
  if verified is not None:
    VerifiedFiles(dst, record, common).save(verified)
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
  verified = None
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
    verified = verify_raw(staging, files, common, progress)
    require(not dst.exists(), "归档期间目标目录已出现")
    staging.rename(dst)
    common.sync_dir(dst.parent)
  require(common.tree(src) == snapshot, "原始文件在归档期间发生变化，请重新检查")
  commit_index(ds, cfg, index, record)
  if verified is not None:
    VerifiedFiles(dst, record, common).save(verified)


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
  if cfg.get("local_realign"):
    require(
      action == "check" and not cfg.get("pi"),
      "本地重对齐数据已关联，不能重复归档或清理原件",
    )
  if action == "clean_online":
    s.update(prepared=False)
    if cfg.get("pi"):
      from scripts.process_workbench.ingestion.pi_transfer import clean_device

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
    new = False
    index = ledger(ds, cfg["date"])
    s["rows"] = index["rows"]
    if cfg.get("local_realign"):
      require(
        index["batches"].get(name, {}).get("kind") == "local_realign_v1",
        "缺少本地重对齐索引",
      )
    if (
      action == "check"
      and name in index["batches"]
      and (
        not s.get("pi_requested")
        if cfg.get("pi")
        else cfg.get("local_realign") or source_removed(Path(cfg["sources"][0]), name)
      )
    ):
      s["archived"] = False
      inspect_archive(ds, index, job.progress, by_trial=bool(cfg.get("pi")))
      s["archived"] = True
      msg = f"已核验归档 · {len(index['batches'])} 个批次，共 {len(index['rows'])} 条 · 无需重复归档"
      if cfg.get("local_realign"):
        msg = f"本地重对齐已核验 · {len(index['batches'])} 个批次，共 {len(index['rows'])} 条 · 请保留关联原片"
      if cfg.get("pi"):
        from scripts.process_workbench.ingestion.pi_transfer import journal

        if (journal(ds, name) / "cleanup_pending.json").exists():
          msg += " · 设备清理结果待核对，请勿重复清理"
    elif cfg.get("pi"):
      from scripts.process_workbench.ingestion.pi_transfer import run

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
    if capture.continuous(cfg) and s.get("prepared") and (cfg.get("pi") or new):
      s["archived"] = False
    if capture.continuous(cfg) and not cfg.get("local_realign") and s.get("archived"):
      from ..reconstruction.timing import processing_index

      s["archived"] = False
      effective = processing_index(
        ds, cfg, ledger(ds, cfg["date"]), create=job.progress, verify=True
      )
      s.update(rows=effective["rows"], archived=True)
      passed = sum(not row["excluded"] for row in s["rows"])
      msg += f" · 开始音对齐通过 {passed} / {len(s['rows'])} 条"
      if passed != len(s["rows"]):
        s.pop("cleanup_key", None)
        msg += " · 未通过的试次已标记，保留原件"
    report.write_text(msg + "\n", encoding="utf-8")
    with (job.run / "mapping.csv").open("w", encoding="utf-8-sig", newline="") as f:
      writer = csv.DictWriter(
        f,
        fieldnames=["trial", "batch", "clip", "frames", "start_ns", "stop_ns"]
        + (["issue"] if any(r.get("issue") for r in s["rows"]) else []),
      )
      writer.writeheader()
      writer.writerows(
        {k: row.get(k, "") for k in writer.fieldnames} for row in s["rows"]
      )
    return ("归档完成 · " if action == "archive" else "预检通过 · ") + msg
  except Exception as exc:
    report.write_text(str(exc), encoding="utf-8")
    raise

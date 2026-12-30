"""Wired UMI protocol. Receiving and authorizing device cleanup are separate jobs."""

import json
import re
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from scripts.process_workbench.ingestion import online_archive as online
from scripts.process_workbench.ingestion.offline_archive import safe_dir
from scripts.process_workbench.ingestion.online_archive import read, require


@contextmanager
def connection(expected=None, *, trial=False):
  _, _, transfer = online.tools()
  _, settings = transfer.read_config(transfer.parse_args([]))
  try:
    with transfer.connect(settings, trial) as link:
      require(
        expected is None or link.connection == expected,
        "设备或连接配置已改变，请重新扫描树莓派",
      )
      yield link
  except (OSError, ValueError) as exc:
    raise ValueError(
      f"有线回传失败 · {exc}（本机 {settings['pc_ip']}，树莓派 {settings['pi_ip']}）"
    ) from exc


def scan(rotate=None, *, on_progress=None):
  """Only a separately confirmed, still-idle active batch may roll over."""
  with connection(rotate["connection"] if rotate else None) as link:
    info = link.request("scan")
    if rotate and rotate["item"]["phase"] == "RECOVERABLE":
      item = rotate["item"]
      require(
        item in info["batches"] and info["capture"] in ("ready", "idle"),
        "采集状态已变化，请重新扫描",
      )
      for previous in info["batches"]:
        name = previous["batch"]
        if (
          previous["phase"] == "RECOVERABLE"
          and name[:14] == item["batch"][:14]
          and name < item["batch"]
        ):
          link.request("recover", batch=name)
      result = link.request("recover", batch=item["batch"])
      require(
        result["batch"] == item["batch"] and result["passed"] > 0,
        f"补下载后未通过验收 · {result.get('failed', {})}",
      )
      info = link.request("scan")
    elif rotate:
      active = [b for b in info["batches"] if b["phase"] == "ACTIVE"]
      selected = rotate["item"]
      require(
        info["capture"] == "ready"
        and active == [selected]
        and selected["completed"] > 0,
        "待机状态或采集条数已变化，请重新扫描",
      )
      # Older Pi versions send just the final reply. Only opt in here, never
      # during scan, transfer or cleanup. Always wait for the final batch ID.
      reply = link.request("rotate", progress=on_progress is not None)
      checked = 0
      while "audited" in reply:
        require(
          on_progress is not None
          and reply.get("batch") == selected["batch"]
          and reply.get("total") == selected["completed"]
          and type(reply["audited"]) is int
          and checked < reply["audited"] <= selected["completed"],
          "收尾进度与所选批次不符，请重新扫描",
        )
        checked = reply["audited"]
        on_progress(checked, selected["completed"])
        data = link.proc.stdout.readline()
        require(data, "收尾连接中断，请重新扫描确认批次状态")
        reply = json.loads(data)
      require(reply.get("batch") == selected["batch"], "收尾结果不符，请重新扫描")
      info = link.request("scan")
      require(
        any(
          b["batch"] == selected["batch"]
          and (
            (b["phase"] == "READY" and b["episodes"] == selected["completed"])
            or (
              b["phase"] == "PARTIAL"
              and b["total"] == selected["completed"]
              and 0 < b["episodes"] < b["total"]
            )
          )
          for b in info["batches"]
        ),
        "批次尚未通过收尾检查，请重新扫描",
      )
    return dict(info, connection=link.connection)


def ready(link, cfg):
  info = link.request("scan")
  rows = [b for b in info["batches"] if b["batch"] == cfg["batch"]]
  require(
    len(rows) == 1
    and rows[0]["phase"] in ("READY", "PARTIAL")
    and rows[0].get("accepted_ids") == cfg.get("pi_accepted_ids")
    and rows[0]["episodes"] == cfg["pi_count"],
    "批次未就绪、数量变化或存在未完成清理，请重新扫描",
  )
  require(
    rows[0].get("last") not in ("X3_PENDING", "CLEANUP_PENDING", "CLEANED"),
    "设备清理状态待核对，请检查两端回执",
  )
  require(
    info["capture"] in ("ready", "idle", "starting"), "采集程序忙，请等到待机后重试"
  )


def begin(link, cfg, common):
  ready(link, cfg)
  response = link.request("begin", batch=cfg["batch"])
  token, m = response["token"], response["manifest"]
  summary = m["summary"]
  require(
    re.fullmatch("[0-9a-f]{32}", token)
    and m["version"] in (1, 2)
    and summary["batch"] == cfg["batch"]
    and summary["episodes"] == cfg["pi_count"]
    and summary.get("accepted_ids") == cfg.get("pi_accepted_ids")
    and common.validate_files(m["files"]) == m["bytes"],
    "设备清单或批次不符",
  )
  return token, m


def receive(job, link, manifest, dst, common):
  """Keep restartable partial files on the same filesystem as the final rename."""
  files, trials = manifest["files"], manifest["summary"]["episodes"]
  raw = safe_dir(dst.parent / ".pi-incoming" / dst.name)
  raw.mkdir(parents=True, exist_ok=True)
  partial = common.tree(raw)
  require(partial.keys() <= files.keys(), "直传暂存目录含未知文件，已停止")
  needed = sum(max(0, v["bytes"] - partial.get(k, [0])[0]) for k, v in files.items())
  require(
    shutil.disk_usage(raw).free >= needed + 128 * 1024**2,
    "归档盘空间不足，保留续传进度",
  )
  sent = 0
  for key, item in online.trial_files(
    files,
    trials,
    dst.name,
    "树莓派有线直传",
    job.progress,
    ids=manifest["summary"].get("accepted_ids"),
  ):
    sent += link.receive(key, raw / key, item)
  return raw, sent


def journal(ds, name):
  return safe_dir(ds / "single/workbench/pi_receipts" / name)


def finish(link, receipt, folder, common):
  """Persist intent before sending. Missing acknowledgement never means success."""
  cleaning = receipt["cleanup"]
  log = safe_dir(folder / receipt["token"])
  log.mkdir(parents=True, exist_ok=False)
  common.save(log / "receipt.json", receipt)
  require(read(log / "receipt.json") == receipt, "本机回执读回失败")
  pending = folder / "cleanup_pending.json"
  if cleaning:
    require(not pending.exists(), "上次清理结果待核对，禁止重复请求")
    common.save(pending, receipt)
  try:
    ack = link.request("finish", receipt=receipt)
    require(ack["phase"] == ("CLEANED" if cleaning else "VERIFIED"), "设备未确认回执")
    if receipt["clean_x3"]:
      require(
        ack["camera"]["confirmed"]
        == (receipt["episodes"] if receipt.get("remove_accepted", True) else 0)
        + len(receipt.get("discard_ids", [])),
        "相机原片清理结果待核对",
      )
    ack.update(batch=receipt["batch"], completed_utc=common.now())
    common.save(log / "result.json", ack)
    require(read(log / "result.json") == ack, "设备回执读回失败")
    if cleaning:
      pending.unlink()
      common.sync_dir(folder)
    return ack
  except Exception as exc:
    msg = (
      "设备清理结果待核对，禁止重复清理"
      if cleaning
      else "本机已校验，设备回执待核对，可重新检查后续传"
    )
    raise ValueError(f"{msg} · {log} · {exc}") from exc


def batches(cfg):
  rows = [
    *cfg.get("pi_recovered", []),
    dict(
      batch=cfg["batch"],
      episodes=cfg["pi_count"],
      accepted_ids=cfg.get("pi_accepted_ids"),
    ),
  ]
  names = set()
  for row in rows:
    name = row["batch"]
    require(
      online.BATCH.fullmatch(name)
      and name.split("_")[1] == cfg["date"]
      and name not in names
      and type(row["episodes"]) is int
      and 0 < row["episodes"] <= 999,
      "归档批次重复、日期不符或段数错误",
    )
    names.add(name)
    current = dict(cfg, batch=name, pi_count=row["episodes"])
    current.pop("pi_recovered", None)
    current.pop("pi_accepted_ids", None)
    if row.get("accepted_ids"):
      current["pi_accepted_ids"] = row["accepted_ids"]
    yield current


def run(job, action, index):
  group = list(batches(job.cfg))
  if len(group) == 1:
    return run_one(job, action, index)
  state = job.state
  total = sum(c["pi_count"] for c in group)
  require(
    len(index["rows"])
    + sum(c["pi_count"] for c in group if c["batch"] not in index["batches"])
    <= 999,
    "追加后超过 999 条，请另建同日任务",
  )
  checked = state.pop("checked_key", {})
  if action == "archive":
    require(checked.get("group") == group, "归档范围变化，请重新检查")
  keys, clean, size = {}, {}, 0
  for cfg in group:
    name = cfg["batch"]
    child = SimpleNamespace(cfg=cfg, ds=job.ds, state={}, progress=job.progress)
    if action == "archive":
      child.state["checked_key"] = checked["keys"][name]
    run_one(child, action, index)
    if action == "check":
      keys[name] = child.state["checked_key"]
    elif child.state.get("cleanup_key"):
      clean[name] = child.state["cleanup_key"]
      size += child.state["source_bytes"]
  if action == "check":
    state.update(prepared=True, checked_key=dict(group=group, keys=keys))
    return f"已核对 {len(group)} 批，共 {total} 条通过验收。点击「数据归档」一起直传。"
  state.update(archived=True, rows=index["rows"], pi_requested=False, source_bytes=size)
  if clean:
    state["cleanup_key"] = dict(groups=clean)
  return f"已归档并核验 {len(group)} 批，共 {total} 条，保留原批次和段号。"


def run_one(job, action, index):
  cfg, ds, state = job.cfg, job.ds, job.state
  name = cfg["batch"]
  known = index["batches"].get(name)
  dst = safe_dir(ds / online.RAW / name)
  folder = journal(ds, name)
  require(
    not (folder / "cleanup_pending.json").exists(),
    "设备清理结果待核对，请查看设备与本机回执",
  )
  require(not (ds / "single/raw/x3").exists(), "禁止向离线任务追加")
  require(known or len(index["rows"]) + cfg["pi_count"] <= 999, "追加后超过 999 条")
  require(not known or dst.is_dir(), "已归档的原始目录缺失")
  require(
    not ({p.name for p in dst.parent.glob("live_*")} - set(index["batches"]) - {name}),
    "存在未提交的其他批次，请先恢复映射",
  )
  common, summarize, _ = online.tools()
  job.progress("核对树莓派批次", name, 0, cfg["pi_count"])
  with connection(cfg["pi"], trial=cfg["pi"]["trial"]) as link:
    if action == "check":
      ready(link, cfg)
      state.update(
        prepared=True,
        checked_key=dict(batch=name, connection=cfg["pi"], count=cfg["pi_count"]),
      )
      return (
        f"树莓派已就绪 · {name} · {cfg['pi_count']} 条 · 点击「数据归档」开始或继续直传"
      )
    require(
      state.pop("checked_key", None)
      == dict(batch=name, connection=cfg["pi"], count=cfg["pi_count"]),
      "请重新检查树莓派输入",
    )
    token, m = begin(link, cfg, common)
    if known:
      require(known["files_hash"] == common.digest(m["files"]), "同名批次内容冲突")
    pin = folder / "manifest.json"
    if pin.exists():
      require(read(pin) == m, "设备清单与上次直传不符，已停止")
    else:
      common.save(pin, m)
    raw, sent = (dst, 0) if dst.exists() else receive(job, link, m, dst, common)
    snapshot = online.verify_raw(
      raw,
      m["files"],
      common,
      job.progress,
      trials=cfg["pi_count"],
      ids=cfg.get("pi_accepted_ids"),
    )
    require(online.recording_date(raw) == cfg["date"], "归档日期与采集日不一致")
    online.validate_capture(cfg, raw)
    with tempfile.TemporaryDirectory() as tmp:
      summary = summarize(raw, Path(tmp), m["summary"])
      recordings = read(Path(tmp) / "recordings.json")
    key = dict(
      files_hash=common.digest(m["files"]), recordings_hash=summary["recordings_hash"]
    )
    online.map_clips(index, name, key, recordings)
    require(common.tree(raw) == snapshot, "直传校验期间原始文件变化")
    receipt = dict(
      batch=name,
      token=token,
      manifest=common.digest(m),
      verified=True,
      cleanup=False,
      clean_x3=False,
      files_hash=key["files_hash"],
      file_count=len(m["files"]),
      bytes=m["bytes"],
      received=sent,
      reused=m["bytes"] - sent,
      archive=str(dst),
      connection=link.connection,
      verified_utc=common.now(),
      **summary,
    )
    ack = finish(link, receipt, folder, common)
  online.validate_receipt(name, common, receipt, ack, m, token)
  require(common.tree(raw) == snapshot, "设备确认期间文件发生变化")
  if raw != dst:
    require(not dst.exists(), "归档目标已出现，已停止")
    raw.rename(dst)
    common.sync_dir(dst.parent)
  record = dict(manifest=m, receipt=receipt, result=ack, recordings=recordings)
  online.commit_index(ds, cfg, index, record)
  online.VerifiedFiles(dst, record, common).save(snapshot)
  state.update(
    archived=True,
    rows=index["rows"],
    pi_requested=False,
    source_bytes=m["bytes"],
    cleanup_key=dict(
      **key, manifest=receipt["manifest"], token=token, connection=link.connection
    ),
  )
  if cfg.get("pi_accepted_ids"):
    if m.get("selective_cleanup") and not cfg["pi"]["trial"]:
      state["cleanup_key"].update(
        discardable=sorted(m["rejected"]), failed=sorted(m["summary"]["failed"])
      )
    else:
      state.pop("cleanup_key", None)
    return f"已回传通过验收的 {cfg['pi_count']} 条 · 原试次编号保留 · 设备原件已保留"
  return f"树莓派直传 · {'重复，已核对' if known else '新增'} {cfg['pi_count']} 条 · 共 {len(index['rows'])} 条 · 设备原件已保留"


def clean_device(job, expected):
  from scripts.process_workbench.core.jobs import load

  choices = load(job.run / "cleanup_choices.json", {})
  keys = expected.get("groups", {job.cfg["batch"]: expected})
  configs = {c["batch"]: c for c in batches(job.cfg)}
  require(keys and keys.keys() <= configs.keys(), "清理批次与任务不符")
  if any("discardable" in key for key in keys.values()):
    require(
      set(choices) == {"discard", "remove_accepted"}, "缺少本次清理选择，未删除设备数据"
    )
  discard = choices.get("discard", {})
  remove = choices.get("remove_accepted", True)
  require(
    type(remove) is bool
    and discard.keys() <= keys.keys()
    and all(
      ids and ids == keys[name].get("discardable") for name, ids in discard.items()
    ),
    "失败试次清理范围不符",
  )
  results = []
  for name, key in keys.items():
    ids = discard.get(name, [])
    if remove or ids:
      child = SimpleNamespace(cfg=configs[name], ds=job.ds, progress=job.progress)
      results.append(clean_one(child, key, remove, ids))
  require(results, "未选择任何清理内容")
  return "；".join(results)


def clean_one(job, expected, remove, discard):
  """Open a new session only after a matching archive job and explicit confirmation."""
  cfg, ds = job.cfg, job.ds
  online.validate_config(cfg)
  require(
    not cfg.get("pi_accepted_ids") or "discardable" in expected, "部分验收批次禁止清理"
  )
  name = cfg["batch"]
  common, _, _ = online.tools()
  folder = journal(ds, name)
  require(
    not (folder / "cleanup_pending.json").exists(), "设备清理结果待核对，禁止重复清理"
  )
  require(
    re.fullmatch("[0-9a-f]{32}", expected["token"])
    and expected["connection"] == cfg["pi"],
    "确认的设备或回执不一致",
  )
  log = folder / expected["token"]
  prior = read(log / "receipt.json")
  m = read(folder / "manifest.json")
  selective = "accepted_ids" in m["summary"]
  if selective:
    require(
      m.get("selective_cleanup")
      and expected.get("discardable") == sorted(m["rejected"])
      and expected.get("failed") == sorted(m["summary"]["failed"]),
      "部分验收批次禁止清理",
    )
  else:
    require(remove and not discard, "清理选项不匹配")
  online.validate_receipt(
    name, common, prior, read(log / "result.json"), m, expected["token"]
  )
  index = online.ledger(ds, cfg["date"])
  key = dict(files_hash=prior["files_hash"], recordings_hash=prior["recordings_hash"])
  require(
    index["batches"].get(name) == key
    and {k: v for k, v in expected.items() if k not in ("discardable", "failed")}
    == dict(
      **key,
      manifest=prior["manifest"],
      token=prior["token"],
      connection=prior["connection"],
    )
    and prior["cleanup"] is False
    and prior["clean_x3"] is False
    and prior["archive"] == str(ds / online.RAW / name),
    "归档、设备或回执已变化，停止清理",
  )
  raw = safe_dir(ds / online.RAW / name)
  snapshot = common.tree(raw)
  online.inspect_archive(ds, index, job.progress, by_trial=True)
  with connection(cfg["pi"], trial=cfg["pi"]["trial"]) as link:
    token, current = begin(link, cfg, common)
    require(current == m, "设备原件与归档清单不一致，停止清理")
    require(
      common.tree(raw) == snapshot and online.ledger(ds, cfg["date"]) == index,
      "归档在清理前发生变化，停止清理",
    )
    job.progress("确认设备清理", name, 0, 0)
    receipt = dict(
      prior,
      token=token,
      verified_utc=common.now(),
      received=0,
      reused=m["bytes"],
      cleanup=True,
      clean_x3=not link.connection["trial"],
    )
    if selective:
      receipt.update(remove_accepted=remove, discard_ids=[int(i) for i in discard])
    finish(link, receipt, folder, common)
  if selective:
    return f"{name} 已清理归档成功 {cfg['pi_count'] if remove else 0} 条、失败 {len(discard)} 条"
  if cfg["pi"]["trial"]:
    return f"已确认清理隔离演练副本 · {name}"
  return f"已确认清理树莓派批次及对应 X3 原片 · {name}"

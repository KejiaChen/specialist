"""Wired UMI protocol. Receiving and authorizing device cleanup are separate jobs."""

import re
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

from scripts.process_workbench import online_archive as online
from scripts.process_workbench.online_archive import read, require
from scripts.process_workbench.workbench_archive import safe_dir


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


def scan(rotate=None):
  """Only a separately confirmed, still-idle active batch may roll over."""
  with connection(rotate["connection"] if rotate else None) as link:
    info = link.request("scan")
    if rotate:
      active = [b for b in info["batches"] if b["phase"] == "ACTIVE"]
      selected = rotate["item"]
      require(
        info["capture"] == "ready"
        and active == [selected]
        and selected["completed"] > 0,
        "待机状态或采集条数已变化，请重新扫描",
      )
      require(
        link.request("rotate")["batch"] == selected["batch"], "收尾结果不符，请重新扫描"
      )
      info = link.request("scan")
      require(
        any(
          b["batch"] == selected["batch"]
          and b["phase"] == "READY"
          and b["episodes"] == selected["completed"]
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
    and rows[0]["phase"] == "READY"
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
    files, trials, dst.name, "树莓派有线直传", job.progress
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
        ack["camera"]["confirmed"] == receipt["episodes"], "相机原片清理结果待核对"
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


def run(job, action, index):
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
      raw, m["files"], common, job.progress, trials=cfg["pi_count"]
    )
    require(online.recording_date(raw) == cfg["date"], "归档日期与采集日不一致")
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
  state.update(
    archived=True,
    rows=index["rows"],
    pi_requested=False,
    source_bytes=m["bytes"],
    cleanup_key=dict(
      **key, manifest=receipt["manifest"], token=token, connection=link.connection
    ),
  )
  return f"树莓派直传 · {'重复，已核对' if known else '新增'} {cfg['pi_count']} 条 · 共 {len(index['rows'])} 条 · 设备原件已保留"


def clean_device(job, expected):
  """Open a new session only after a matching archive job and explicit confirmation."""
  cfg, ds = job.cfg, job.ds
  online.validate_config(cfg)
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
  online.validate_receipt(
    name, common, prior, read(log / "result.json"), m, expected["token"]
  )
  index = online.ledger(ds, cfg["date"])
  key = dict(files_hash=prior["files_hash"], recordings_hash=prior["recordings_hash"])
  require(
    index["batches"].get(name) == key
    and expected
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
    finish(link, receipt, folder, common)
  if cfg["pi"]["trial"]:
    return f"已确认清理隔离演练副本 · {name}"
  return f"已确认清理树莓派批次及对应 X3 原片 · {name}"

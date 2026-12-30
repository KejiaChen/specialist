"""Reconstruct immutable online trial versions and publish the normal batch report."""

import csv
import gc
import hashlib
import json
import multiprocessing
import os
import subprocess
import tempfile
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from functools import partial
from pathlib import Path

from scripts.process_workbench.core.paths import CONFIGS, SCRIPTS
from scripts.process_workbench.ingestion import online_archive as a
from scripts.process_workbench.reconstruction.timing import (
  processing_index,
  timing_folder,
)
from scripts.process_workbench.vision.image_config import ONLINE, SD57, SD57_MODE
from scripts.reconstruction_reports import publish_reports

PROFILE = CONFIGS / "x3_usb4k.json"
FIELDS = (
  "trial",
  "pairing_status",
  "reconstruction",
  "estimate",
  "state_status",
  "state_rrd",
  "state_start_s",
  "state_end_s",
  "state_boundary",
  "online_key",
)


def source_profile(ds, row):
  clip = ds / a.RAW / row["batch"] / row["clip"]
  window = a.read(clip / "window.json")
  if window.get("mode") == SD57_MODE:
    return dict(
      mode=SD57_MODE,
      calibration="INSV offset_v3",
      readout_ms=window["readout_ms"],
      serial=a.plain(clip / "x3/camera_serial.txt").read_text().strip(),
      lens_size=SD57.native,
    )
  return json.loads(PROFILE.read_text())


def version_key(index, row, args, *, profile=None):
  if profile is None:
    profile = json.loads(PROFILE.read_text())
  sd57 = profile.get("mode") == SD57_MODE
  inputs = dict(
    version=1,
    batch=row["batch"],
    clip=row["clip"],
    trial=row["trial"],
    hashes=index["batches"][row["batch"]],
    calibration=profile,
    anchor_ids=args.anchor_ids,
    anchor_size=float(args.anchor_size),
    scale=SD57.scale if sd57 else ONLINE.scale,
    window=[row["start_ns"], row["stop_ns"]],
  )
  if row.get("timing_hash"):
    inputs["timing_hash"] = row["timing_hash"]
  return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def existing(root, key):
  for folder in sorted(root.glob(f"{key}_*"), reverse=True):
    marker = folder / "complete.json"
    if not marker.is_file():
      continue
    try:
      meta = a.read(marker)
    except (ValueError, OSError):
      continue
    if (
      meta.get("key") != key
      or not meta.get("sizes")
      or not all(
        (folder / k).is_file() and (folder / k).stat().st_size == size
        for k, size in meta["sizes"].items()
      )
    ):
      continue
    return folder
  return None


def state_scale(folder):
  manifest = a.read(folder / "online.json")
  return SD57.scale if manifest.get("mode") == SD57_MODE else ONLINE.scale


def solve(clip, root, key, trial, args, log, state_result, *, timing=None):
  from scripts import estimate as estimator
  from scripts import state as state_layer
  from scripts.process_workbench.reconstruction.base import convert
  from specialist.vi_ba.configs import AnchorCfg, Args, FrontendCfg

  a.safe_dir(root).mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory(prefix=".build-", dir=root) as tmp:
    stage = Path(tmp)
    base = convert(clip, stage, trial, timing=timing)
    scale = state_scale(stage)

    anchor = AnchorCfg(
      tuple(map(int, args.anchor_ids.split(","))), float(args.anchor_size)
    )
    with redirect_stdout(log), redirect_stderr(log):
      try:
        estimator.main(
          Args(
            base=base,
            anchor=anchor,
            output_dir=stage,
            frontend=FrontendCfg(gpu_flow=False),
          ),
          persistent_flow=True,
        )
        state_layer.main(
          state_layer.Args(
            base=base,
            trial_manifest=stage / "online.json",
            scale=scale,
            output_dir=stage,
          )
        )
      except SystemExit as exc:
        raise RuntimeError(f"重建未完成：{exc}") from exc
    estimate = stage / "estimate" / base.name
    state = state_result(estimate, "online", scale=scale)
    if (
      not state
      or not (stage / "blueprints/specialist.rbl").is_file()
      or not (stage / "viz" / base.name).is_file()
    ):
      raise ValueError("在线重建输出不完整")
    sizes = {
      str(f.relative_to(stage)): f.stat().st_size
      for f in stage.rglob("*")
      if f.is_file()
    }
    (stage / "complete.json").write_text(
      json.dumps(dict(key=key, sizes=sizes, flow="opencv_dis_cpu_v1"), indent=2)
    )
    target = root / f"{key}_{time.time_ns()}"
    stage.rename(target)
    return target


def verification_progress(phase, current, done, total):
  print(f"重建校验 {done} {total} {phase} {current}", flush=True)


def run_trial(ds, parent, run, n, row, key, args, state_result, folder):
  started = time.perf_counter()
  result = dict(
    trial=n,
    pairing_status="not_requested",
    state_boundary="online",
    online_key=key,
  )
  status = "reused" if folder else "built"
  with (run / "logs" / f"{n}_reconstruction.log").open("w") as log:
    try:
      if not folder:
        clip = ds / a.RAW / row["batch"] / row["clip"]
        folder = solve(
          clip,
          parent / n,
          key,
          n,
          args,
          log,
          state_result,
          timing=timing_folder(ds, row),
        )
      session = a.read(folder / "online.json")["session_id"]
      estimate = folder / "estimate" / f"{session}.rrd"
      state, (lo, hi) = state_result(estimate, "online", scale=state_scale(folder))
      result.update(
        reconstruction=status,
        estimate=estimate,
        state_status=status,
        state_rrd=state,
        state_start_s=lo,
        state_end_s=hi,
      )
    except Exception:
      traceback.print_exc(file=log)
      result.update(reconstruction="reconstruction_error", state_status="error")
    finally:
      if status == "built":
        from specialist_dataset.frames import release_videos

        release_videos()
        gc.collect()
      print(f"[trial] seconds={time.perf_counter() - started:.6f}", file=log)
  return result


def cpu_groups(cpus):
  # Split each half of the affinity mask across lanes. On the capture workstation
  # this keeps SMT siblings together and gives each lane 4 P-cores and 8 E-cores.
  cpus = sorted(cpus)
  if len(cpus) < 2:
    return [cpus]
  mid = len(cpus) // 2
  first, second = cpus[:mid], cpus[mid:]
  left = len(first) // 2
  right = (len(second) + 1) // 2
  return [first[:left] + second[:right], first[left:] + second[right:]]


def init_worker(cpus):
  os.sched_setaffinity(0, cpus)
  print(f"CPU 光流进程 {os.getpid()} 核心 {cpus}", flush=True)


def build_trials(tasks, progress, record):
  if not tasks:
    return
  groups = cpu_groups(os.sched_getaffinity(0))
  if len(tasks) == 1 or len(groups) == 1:
    for n, task in tasks.items():
      progress([n])
      record(task())
    return

  # Spawn clean interpreters so CUDA and native video readers are never forked.
  # Only submit the next trial once a lane is free. Both stay in the job session.
  with ExitStack() as stack:
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
      if name in os.environ:
        stack.callback(os.environ.__setitem__, name, os.environ[name])
      else:
        stack.callback(os.environ.pop, name, None)
      os.environ[name] = "1"
    remaining = iter(tasks.items())
    pending = {}

    def submit(pool):
      item = next(remaining, None)
      if item:
        n, task = item
        pending[pool.submit(task)] = (pool, n)

    pools = []
    try:
      for group in groups:
        pool = stack.enter_context(
          ProcessPoolExecutor(
            max_workers=1,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=init_worker,
            initargs=(group,),
          )
        )
        pools.append(pool)
        submit(pool)
      while pending:
        progress([n for _, n in pending.values()])
        finished, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in finished:
          pool, _ = pending.pop(future)
          record(future.result())
          submit(pool)
    except BaseException:
      for pool in pools:
        pool.terminate_workers()
      raise


def batch(ds, args, state_result, *, output_root=None):
  cfg = a.read(ds / "single/workbench/config.json")
  a.validate_config(cfg)
  original = a.ledger(ds, cfg["date"])
  index = processing_index(
    ds,
    cfg,
    original,
    verify=not args.list_existing,
    reuse_progress=verification_progress
    if not args.list_existing and not args.view
    else None,
  )
  rows = {r["trial"]: r for r in index["rows"] if not r["excluded"]}
  trials = args.trials or list(rows)
  a.require(trials and set(trials) <= rows.keys(), "请选择已归档在线试次")
  a.require(
    not args.calibration and not args.pairing_dir and not args.reconstruction_run,
    "在线任务不支持 Vicon 标定",
  )
  # A fresh, separate root isolates both outputs and report publication in validation runs.
  output = ds if output_root is None else a.safe_dir(output_root)
  if output_root is not None:
    a.require(
      not output.is_relative_to(ds) and output.is_absolute(), "测试目录须独立于原任务"
    )
    output.mkdir(exist_ok=False)
  parent = a.safe_dir(output / "single/processed/online")
  keys = {
    n: version_key(index, rows[n], args, profile=source_profile(ds, rows[n]))
    for n in trials
  }
  cached = {n: existing(parent / n, keys[n]) for n in trials}
  if args.list_existing:
    print(json.dumps([n for n in trials if cached[n]]))
    return 0
  if args.view:
    folder = cached[trials[0]]
    a.require(folder, "该试次尚无匹配当前参数的在线重建")
    env = dict(os.environ, SPECIALIST_DATASET=str(folder))
    for k in ("SPECIALIST_SESSION", "SPECIALIST_ASSET"):
      env.pop(k, None)
    return subprocess.run(
      ["bash", SCRIPTS / "view-reconstruction.sh"], env=env
    ).returncode
  a.require(args.reconstruction_only, "在线任务请使用 --reconstruction-only")
  a.inspect_archive(ds, original, verification_progress, reuse=True)
  reports = a.safe_dir(output / "single/reconstruction")
  reports.mkdir(parents=True, exist_ok=True)
  run = Path(tempfile.mkdtemp(prefix="run_online_", dir=reports))
  print("运行目录", run, flush=True)
  (run / "logs").mkdir()
  (run / "parameters.txt").write_text(
    f"dataset={ds}\nanchor_ids={args.anchor_ids}\nanchor_size_m={args.anchor_size}\nstate_boundary=online\n"
  )
  results = {}
  written = 0
  with (run / "reconstruction.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=FIELDS)
    writer.writeheader()

    def progress(active):
      current = ",".join(active) or "-"
      print(f"重建进度 {len(results)} {len(trials)} {current}", flush=True)

    def record(result):
      nonlocal written
      n = result["trial"]
      results[n] = result
      print(n, result["reconstruction"], flush=True)
      # Only the parent writes the report, in selection order even if lane 2 wins.
      while written < len(trials) and trials[written] in results:
        writer.writerow(results[trials[written]])
        written += 1
      stream.flush()

    tasks = {}
    for n in trials:
      folder = (
        cached[n] if n not in args.regenerate and not args.overwrite_state else None
      )
      task = partial(
        run_trial, ds, parent, run, n, rows[n], keys[n], args, state_result, folder
      )
      if folder:
        if len(results) % 10 == 0:
          progress([])
        record(task())
      else:
        tasks[n] = task
    build_trials(tasks, progress, record)
    progress([])
  publish_reports(run, reports)
  return int(
    any(r["reconstruction"] == "reconstruction_error" for r in results.values())
  )

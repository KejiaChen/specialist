"""Offline Xense features for a portable Specialist mother dataset."""

import argparse
import csv
import json
import tempfile
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
import yaml

if __package__ and __package__.endswith(".tactile"):
  from ..core.paths import CONFIGS, SCRIPTS
  from .reader import FILES, component, digest, load_arrays, manifest
  from .xense_reference import load_reference
elif __package__:
  from .tactile_reader import FILES, component, digest, load_arrays, manifest
  from .xense_reference import load_reference
else:
  from tactile_reader import FILES, component, digest, load_arrays, manifest
  from xense_reference import load_reference

OUTPUTS = {
  "depth": "Depth",
  "fine_depth": "FineDepth",
  "coarse_depth": "CoarseDepth",
  "wrench": "ForceResultant",
  "force_map": "Force",
  "force_norm": "ForceNorm",
  "flow": "Flow",
  "marker_2d": "Marker2D",
  "marker_displacement": "Marker2D",
  "mesh_3d": "Mesh3D",
  "mesh_flow": "Mesh3DFlow",
  "mesh_norm": "Mesh3DNorm",
  "rectify": "Rectify",
  "difference": "Difference",
  "aug_difference": "AugDifference",
  "img_float": "ImgFloat",
  "marker_free": "ImgMarkerFree",
  "marker_enhance": "ImgMarkerEnhance",
  "object_enhance": "ImgObjEnhance",
}
IMAGES = {"rectify", "difference", "aug_difference"}
DEPTH = {"depth", "fine_depth"}


def options(argv):
  here = Path(__file__).resolve().parent
  source = __package__ and __package__.endswith(".tactile")
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--root", type=Path, default=SCRIPTS if source else here.parent)
  parser.add_argument("--cache", type=Path, help="default: ROOT/tactile_features")
  parser.add_argument("--config", type=Path)
  selection = parser.add_mutually_exclusive_group(required=True)
  selection.add_argument("--trials", nargs="+")
  selection.add_argument("--all", action="store_true")
  parser.add_argument("--features", nargs="+", choices=OUTPUTS)
  parser.add_argument("--sensors", nargs="+")
  parser.add_argument("--version")
  parser.add_argument("--fps", type=int, choices=(30, 120))
  parser.add_argument("--depth-size", type=int, nargs=2, metavar=("H", "W"))
  parser.add_argument("--image-size", type=int, nargs=2, metavar=("H", "W"))
  parser.add_argument(
    "--verify", action="store_true", help="verify checksums of existing features"
  )
  args = parser.parse_args(argv)
  cfg = yaml.safe_load(((CONFIGS if source else here) / "tactile.yaml").read_bytes())
  if args.config:
    extra = yaml.safe_load(args.config.read_bytes())
    if not isinstance(extra, dict) or extra.keys() - (cfg.keys() | {"sensors"}):
      parser.error("未知 YAML 参数")
    cfg.update(extra)
  for key, val in cfg.items():
    if getattr(args, key) is None:
      setattr(args, key, val)
  component(args.version)
  if args.fps not in (30, 120):
    parser.error("fps 应为 120 或 30")
  for size in (args.depth_size, args.image_size):
    if size is not None and (
      not isinstance(size, list)
      or len(size) != 2
      or any(type(v) is not int or v < 1 for v in size)
    ):
      parser.error("尺寸应为 [高, 宽] 或 null")
  for items in (
    args.features,
    args.sensors if args.sensors is not None else ["default"],
  ):
    if not isinstance(items, list) or not items or len(set(items)) != len(items):
      parser.error("特征和通道应为不重复的非空列表")
    for item in items:
      component(item)
  if set(args.features) - OUTPUTS.keys():
    parser.error(f"未知特征，可选 {list(OUTPUTS)}")
  args.cache = args.cache or args.root / "tactile_features"
  return args


def select_frames(folder, sensor, parquet):
  window = json.loads((folder / "window.json").read_bytes())
  offset = json.loads((folder / "validity_pi_ns.json").read_bytes())[
    "tactile_center_add_ns"
  ]
  if type(offset) is not int:
    raise ValueError(f"{folder} 触觉曝光校正无效")
  selected = {}
  if parquet:
    import pyarrow.parquet as pq

    columns = [
      f"frame_{sensor}",
      f"center_pi_ns_{sensor}",
      f"tactile_valid_{sensor}",
      "exposure_center_pi_ns",
    ]
    for path in parquet:
      table = pq.read_table(path, columns=columns)
      for frame, ns, valid, ts in zip(
        *(c.to_pylist() for c in table.columns), strict=True
      ):
        if valid:
          if ns > ts or selected.setdefault(frame, ns) != ns:
            raise ValueError(f"{path} 触觉索引不一致")
  stream = folder / f"tactile_{sensor}"
  rows = []
  last = -1
  with (stream / "frames.csv").open(encoding="utf-8-sig", newline="") as src:
    for i, row in enumerate(csv.DictReader(src)):
      ns = int(row["pi_ns"]) + offset
      if int(row["frame"]) != i or ns <= last:
        raise ValueError(f"{stream} 触觉帧号或时间顺序异常")
      last = ns
      if (
        int(row["error"])
        or int(row["bytes"]) <= 0
        or not window["start_ns"] <= ns < window["stop_ns"]
      ):
        continue
      if parquet and selected.get(i) != ns:
        continue
      rows.append((i, ns, int(row["offset"]), int(row["bytes"])))
  if not rows or (parquet and len(rows) != len(selected)):
    raise ValueError(f"{stream} 缺失有效触觉帧或时间不符")
  return rows


def solve(stream, model, reference, rows, features):
  from xensesdk import Sensor

  keys = list(dict.fromkeys(OUTPUTS[name] for name in features))
  if "marker_displacement" in features:
    keys.append("Marker2DInit")
  outputs = [getattr(Sensor.OutputType, k) for k in keys]
  solver = Sensor.createSolver(sensor_type=model)
  try:
    solver.calibrateSensor(raw_image=reference)
    with stream.open("rb") as src:
      for frame, ns, offset, size in rows:
        src.seek(offset)
        raw = src.read(size)
        if len(raw) != size:
          raise ValueError(f"{stream} 帧 {frame} 不完整")
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape != reference.shape:
          raise ValueError(f"{stream} 帧 {frame} 解码失败或尺寸不符")
        out = solver.selectSensorInfo(
          *outputs, raw_image=image, capture_timestamp=ns / 1e9
        )
        data = dict(zip(keys, [out] if len(keys) == 1 else out, strict=True))
        yield {
          f: data[OUTPUTS[f]]
          if f != "marker_displacement"
          else data["Marker2D"] - data["Marker2DInit"]
          for f in features
        }
  finally:
    solver.release()


def convert(name, value, size):
  array = np.asarray(value)
  if (
    array.dtype.kind not in "uf"
    or not array.size
    or (name == "wrench" and array.shape != (6,))
  ):
    raise ValueError(f"{name} SDK 输出无效 {array.shape}/{array.dtype}")
  if size:
    array = cv2.resize(array, tuple(reversed(size)), interpolation=cv2.INTER_AREA)
  if array.dtype.kind == "f":
    array = array.astype(np.float32, copy=False)
    if not np.isfinite(array).all():
      raise ValueError(f"{name} 含非有限值")
  return array


def write_json(path, doc):
  path.write_text(
    json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
  )


def settings(args, name, sdk):
  size = (
    args.depth_size if name in DEPTH else args.image_size if name in IMAGES else None
  )
  config = dict(
    schema=1,
    feature=name,
    version=args.version,
    sdk=sdk,
    fps=args.fps,
    output="Marker2D - Marker2DInit"
    if name == "marker_displacement"
    else OUTPUTS[name],
    size_hw=size,
  )
  if name == "wrench":
    config["channels"] = ["Fx", "Fy", "Fz", "Tx", "Ty", "Tz"]
  base = args.cache / name / args.version
  base.mkdir(parents=True, exist_ok=True)
  path = base / "config.json"
  if not path.exists():
    with tempfile.TemporaryDirectory(dir=base) as tmp:
      staged = Path(tmp) / "config.json"
      write_json(staged, config)
      try:
        path.hardlink_to(staged)
      except FileExistsError:
        pass
  if json.loads(path.read_bytes()) != config:
    raise ValueError(f"{path} 参数与现有版本不同，请另选 --version")
  return config


def generate(args, configs, sums, trial, sensor, parquet):
  folder = args.root / "sensors" / trial
  stream = folder / f"tactile_{sensor}"
  model, serial, reference = load_reference(folder, sensor)
  paths = [
    folder / n for n in ("xense.json", "zero.bin", "window.json", "validity_pi_ns.json")
  ]
  paths.extend([stream / "frames.csv", stream / "samples.mjpg", *parquet])
  source = {
    str(p.relative_to(args.root)): sums[str(p.relative_to(args.root))] for p in paths
  }
  identity = dict(
    trial=trial,
    sensor=sensor,
    model=model,
    serial_number=serial,
    source=source,
    zero_version=json.loads((folder / "xense.json").read_bytes())["zero_version"],
  )
  pending = {}
  for name, config in configs.items():
    dest = args.cache / name / args.version / trial / sensor
    if dest.exists():
      meta, *_ = load_arrays(dest, args.verify)
      if any(meta.get(k) != v for k, v in (identity | config).items()):
        raise ValueError(f"{dest} 来源或配置不同，请另选 --version")
    else:
      pending[name] = dest
  if not pending:
    print(f"{trial}/{sensor} 已完成，跳过", flush=True)
    return
  rows = select_frames(folder, sensor, parquet)
  print(f"{trial}/{sensor} {len(rows)} 帧，生成 {', '.join(pending)}", flush=True)
  with tempfile.TemporaryDirectory(dir=args.cache, prefix=".generating-") as tmp:
    arrays = {}
    for i, outputs in enumerate(
      solve(stream / "samples.mjpg", model, reference, rows, pending)
    ):
      for name, value in outputs.items():
        a = convert(name, value, configs[name]["size_hw"])
        if i == 0:
          p = Path(tmp) / name
          p.mkdir()
          arrays[name] = np.lib.format.open_memmap(
            p / "values.npy", mode="w+", dtype=a.dtype, shape=(len(rows), *a.shape)
          )
        if arrays[name].shape[1:] != a.shape or arrays[name].dtype != a.dtype:
          raise ValueError(f"{trial}/{sensor}/{name} 输出规格变化")
        arrays[name][i] = a
    frames, centers = np.asarray(rows, dtype=np.int64).T[:2]
    for name, dest in pending.items():
      p = Path(tmp) / name
      np.save(p / "frames.npy", frames)
      np.save(p / "center_pi_ns.npy", centers)
      array = arrays.pop(name)
      array.flush()
      spec = dict(shape=list(array.shape), dtype=str(array.dtype))
      del array
      write_json(
        p / "meta.json",
        identity | configs[name] | spec | {"sha256": {k: digest(p / k) for k in FILES}},
      )
      dest.parent.mkdir(parents=True, exist_ok=True)
      p.rename(dest)


def main(argv=None):
  args = options(argv)
  info = json.loads((args.root / "config/info.json").read_bytes())
  sensors = info["online"]["sensors"]
  if args.sensors and not set(args.sensors) <= set(sensors):
    raise ValueError(f"传感器应选自 {sensors}")
  episodes = {}
  for line in (args.root / "config/episodes.jsonl").read_text().splitlines():
    ep = json.loads(line)
    trial = component(ep["trial"])
    episodes.setdefault(trial, [])
    if args.fps == 30:
      idx = ep["episode_index"]
      episodes[trial].append(
        args.root
        / info["data_path"].format(
          episode_index=idx, episode_chunk=idx // info["chunks_size"]
        )
      )
  trials = list(episodes) if args.all else args.trials
  if unknown := set(trials) - episodes.keys():
    raise ValueError(f"试次不存在 {unknown}")
  sums = manifest(args.root)
  sdk = version("xensesdk")
  configs = {name: settings(args, name, sdk) for name in args.features}
  for trial in trials:
    for sensor in args.sensors or sensors:
      generate(args, configs, sums, trial, sensor, episodes[trial])


if __name__ == "__main__":
  main()

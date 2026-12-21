"""Export the current workstation batch as exposure-aligned LeRobot v2.1 datasets."""

import fcntl
import json
import os
import sys
import tempfile
import tomllib
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from specialist_dataset.read import Recording

if not __package__:
  sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.process_workbench import meta_export
from scripts.process_workbench.image_config import (
  CURRENT,
  FRAME_FORMAT,
  POSE_FRAME,
)
from scripts.process_workbench.meta_states import bounds, image_times, prepare_images
from scripts.process_workbench.training_export_settings import (
  DECO,
  PRESETS,
  ROOT,
  available_name,
  batch_rows,
  export_layout,
  history_steps,
  split_trials,
  validate,
)
from scripts.process_workbench.training_windows import (
  labels as labels,
)

sys.path.insert(0, str(DECO / "scripts"))
from export_fr3_datasets import (
  DATA,
  DEFAULT_DEPLOYMENT,
  VIDEO,
  VIDEO_KEY,
  encode_video,
  read_tcp_transform,
  sample_tcp,
)
from export_x3_ee_relative import (
  FPS,
  LAYOUT,
  TEMPLATE,
  episode_table,
  exposure_segments,
  features,
  mount_pose,
)


def source_recipes(options, info):
  return meta_export.source_recipes(options, info)


def segment_counts(length, recipe):
  """Stored frames include the prefix used only for past observations."""
  stride = FPS // recipe.get("fps", FPS)
  length = (length + stride - 1) // stride
  available = length - recipe["horizon"]
  windows = max(0, available - history_steps(recipe) + 1)
  stored = length if is_frames(recipe) else (available if windows else 0)
  return stored, windows


def training_source(ds, options):
  validate(options)
  if options.get("mother"):
    raise ValueError("训练数据需要选择来源母集")
  source = ds / "single/training" / options["source"]
  try:
    return source, meta_export.load_source(source)
  except (OSError, KeyError, TypeError, ValueError) as exc:
    raise ValueError(
      f"无法读取母集 {source.name}，请检查或重新导出母集。{exc}"
    ) from exc


def preview(ds, options):
  _, (info, episodes) = training_source(ds, options)
  recipes = source_recipes(options, info)
  warnings = meta_export.corner_warnings((info, episodes), recipes)
  parts = {ep["trial"]: ep["split"] for ep in episodes}
  counts = []
  for recipe in recipes:
    usable = set()
    frames = windows = 0
    for ep in episodes:
      size, count = segment_counts(ep["length"], recipe)
      if count:
        usable.add(ep["trial"])
      frames += size
      windows += count
    counts.append(
      dict(
        train=sum(parts[n] == "train" for n in usable),
        val=sum(parts[n] == "val" for n in usable),
        no_windows=sorted(parts.keys() - usable),
        windows=windows,
        frames=frames,
        history_steps=history_steps(recipe),
      )
    )
  destination, names = export_layout(ds / "single/training", recipes)
  return dict(
    eligible=len(parts),
    corner_warnings=warnings,
    skipped=info.get("skipped_trials", {}),
    counts=counts,
    directory=destination.name,
    names=names,
  )


def is_frames(recipe):
  return PRESETS[recipe["preset"]][0] == "frames"


def tool_transforms():
  tcp_values, flange = read_tcp_transform(DEFAULT_DEPLOYMENT)
  with LAYOUT.open("rb") as f:
    layout = tomllib.load(f)["layout"]
  tag_tcp = np.linalg.solve(
    mount_pose(layout["attachment_from_gripper_base"])
    @ mount_pose(layout["gripper_base_from_tag"]),
    flange,
  )
  return tcp_values, flange, tag_tcp


def make_mother(root, ds, state, opts, repo_id, progress):
  from scripts.process_workbench.meta_package import package

  only = opts.get("vicon_only", False)
  kept, skipped = batch_rows(ds, state, vicon_only=only)
  if not kept:
    raise ValueError("应用排除和配对条件后没有可导出的有效 state")
  parts = split_trials(kept, opts)
  params = dict(
    line.split("=", 1)
    for line in (Path(state["build"]) / "parameters.txt").read_text().splitlines()
    if "=" in line
  )
  tcp_values, _, tag_tcp = tool_transforms()
  images = prepare_images(ds, kept, progress)
  episodes, total = [], 0
  for k, n in enumerate(sorted(kept, key=lambda n: (parts[n], n))):
    progress("导出母集", n, k, len(kept))
    row = kept[n]
    with Recording(images[n]) as recording:
      ts = image_times(recording)
      segments = exposure_segments(ts, bounds(row))
      if not segments:
        skipped[n] = "没有连续曝光"
      for seg_id, segment in enumerate(segments):
        times = ts[segment]
        tcp = sample_tcp(recording, times, np.eye(4), tag_tcp, bounds(row))
        if not np.isfinite(tcp).all():
          raise ValueError(f"{n} 含无效 TCP 位姿")
        idx = len(episodes)
        table = episode_table(tcp, times, segment, idx, total, n, seg_id)
        fmt = dict(episode_index=idx, episode_chunk=idx // 1000, video_key=VIDEO_KEY)
        path = root / DATA.format(**fmt)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path)
        encode_video(
          root / VIDEO.format(**fmt),
          recording,
          segment,
          ts,
          width=CURRENT.size,
          height=CURRENT.size,
        )
        episodes.append(
          dict(
            trial=n,
            episode_index=idx,
            segment_index=seg_id,
            # Measured joint labels refer to the reviewed trajectory. Its
            # pose, opening and exposure rows were verified against images[n].
            state_rrd=row["state_rrd"],
            length=len(table),
            tasks=[opts["prompt"]],
            split=parts[n],
          )
        )
        total += len(table)
  if not episodes:
    raise ValueError("没有可用的连续曝光")
  meta = root / "meta"
  meta.mkdir()
  cut = sum(ep["split"] == "train" for ep in episodes)
  info = dict(
    codebase_version="v2.1",
    robot_type="fr3",
    fps=FPS,
    chunks_size=1000,
    total_episodes=len(episodes),
    total_frames=total,
    total_videos=len(episodes),
    total_chunks=(len(episodes) + 999) // 1000,
    total_tasks=1,
    splits={"train": f"0:{cut}", "val": f"{cut}:{len(episodes)}"},
    data_path=DATA,
    video_path=VIDEO,
    features=features(table),
    control_point="fingertip_tcp",
    source_speed=1.0,
    acceptance="x3_state",
    state_boundary=params["state_boundary"],
    reference_anchor_id=int(params["anchor_ids"].split(",")[0]),
    task_name=opts["task"],
    repo_id=repo_id,
    prompt=opts["prompt"],
    skipped_trials=skipped,
    vicon_only=only,
    flange_to_tcp_xyz_xyzw=tcp_values.tolist(),
    tag_from_tcp=tag_tcp.tolist(),
    calibration={},
    frame_format=FRAME_FORMAT,
    pose_frame=POSE_FRAME,
    rotation_representation="quaternion_xyzw",
  )
  info["features"][VIDEO_KEY]["shape"] = CURRENT.shape
  (meta / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
  (meta / "episodes.jsonl").write_text(
    "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in episodes)
  )
  (meta / "tasks.jsonl").write_text(
    json.dumps(dict(task_index=0, task=opts["prompt"]), ensure_ascii=False) + "\n"
  )
  package(root, TEMPLATE, ROOT, rows=kept)
  return kept, {".": dict(episodes=len(episodes), frames=total, skipped=skipped)}


def export(ds, state, opts, training_dir, progress):
  validate(opts)
  training_dir.mkdir(parents=True, exist_ok=True)
  if opts.get("mother"):
    destination = training_dir / available_name(
      "meta", lambda name: os.path.lexists(training_dir / name)
    )
  else:
    source, source_data = training_source(ds, opts)
    opts = dict(opts, recipes=source_recipes(opts, source_data[0]))
    destination, names = export_layout(training_dir, opts["recipes"])
  with tempfile.TemporaryDirectory(dir=training_dir, prefix=".export_") as tmp:
    stage = Path(tmp) / "dataset"
    stage.mkdir()
    if opts.get("mother"):
      kept, outputs = make_mother(
        stage, ds, state, opts, f"{ds.name}_{destination.name}", progress
      )
      total = len(kept)
    else:
      outputs, total = meta_export.make_training(
        stage, destination, opts, names, progress, source, source_data
      )
    fd = os.open(ds, os.O_RDONLY)
    try:
      fcntl.flock(fd, fcntl.LOCK_SH)
      if (
        opts.get("mother")
        and batch_rows(ds, state, vicon_only=opts.get("vicon_only", False))[0] != kept
      ):
        raise ValueError("导出期间有效试次已改变，请重新导出")
      if os.path.lexists(destination):
        raise FileExistsError(destination)
      stage.rename(destination)
    finally:
      os.close(fd)
    progress("导出完成", "", total, total)
  return destination, outputs


if __name__ == "__main__":
  try:
    print(
      json.dumps(preview(Path(sys.argv[1]), json.load(sys.stdin)), ensure_ascii=False)
    )
  except Exception as exc:
    sys.exit(str(exc))

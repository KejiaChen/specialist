"""A portable export selects frames of the original MP4, including odd lengths."""

import errno
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import yaml
from scripts.process_workbench import meta_export as portable
from scripts.process_workbench import workbench_training as wb
from scripts.process_workbench.image_config import CURRENT, FORMATS, LEGACY
from scripts.process_workbench.meta_package import package


def frame_source(root, lengths, fmt=LEGACY):
  info = dict(
    fps=30,
    chunks_size=1000,
    data_path=wb.DATA,
    video_path=wb.VIDEO,
    features={wb.VIDEO_KEY: dict(shape=fmt.shape, info={"video.fps": 30})},
    frame_format="x3_tcp_frames_v1",
    pose_frame="reconstruction_world",
    acceptance="x3_state",
    task_name="test",
    source_report="/private/raw",
  )
  meta = root / "meta"
  meta.mkdir(parents=True)
  (meta / "info.json").write_text(json.dumps(info))
  (root / "export.json").write_text("{}")
  (meta / "tasks.jsonl").write_text("{}\n")
  with (meta / "episodes.jsonl").open("w") as f:
    for i, length in enumerate(lengths):
      ep = dict(
        trial=f"{i:03d}",
        segment_index=0,
        episode_index=i,
        length=length,
        state_rrd="/private/raw",
        split="val" if i == len(lengths) - 1 else "train",
      )
      f.write(json.dumps(ep) + "\n")
      tcp = np.zeros((length, 10))
      tcp[:, 0] = np.arange(length)
      tcp[:, 3] = tcp[:, 7] = 1
      tcp[:, 9] = np.arange(length) / length
      table = wb.episode_table(
        tcp, 2 + np.arange(length) / 30, np.arange(length) + 10, i, 0, ep["trial"], 0
      )
      path, video = portable.paths(root, info, i)
      for item in (path, video):
        item.parent.mkdir(parents=True, exist_ok=True)
      pq.write_table(table, path)
      # The exporter must not open a decoder or modify the bitstream.
      video.write_bytes(f"identical video {i}".encode())
  package(root, wb.TEMPLATE, wb.ROOT)
  return info


@pytest.mark.parametrize(
  "fps,fields",
  [(30, []), (15, ["opening"]), (10, ["ee_relative", "opening"]), (5, ["ee_pose"])],
)
@pytest.mark.parametrize("fmt", FORMATS)
def test_mapped_export(tmp_path, fps, fields, fmt):
  root = tmp_path / "meta"
  meta = frame_source(root, [1, 37, 41], fmt)
  assert (
    json.loads((root / "config/info.json").read_text())["meta_format"] == fmt.version
  )
  out = tmp_path / "training"
  subprocess.run(
    [
      sys.executable,
      root / "tools/export.py",
      "--output",
      out,
      "--chunk-size",
      "3",
      "--fps",
      str(fps),
      "--history-steps",
      "2",
      "--state",
      ",".join(fields) or "none",
    ],
    cwd=tmp_path,
    env=dict(os.environ, PYTHONPATH=""),
    check=True,
  )
  assert "/private" not in (root / "config/info.json").read_text()
  assert "/private" not in (root / "config/episodes.jsonl").read_text()
  info = json.loads((out / "meta/info.json").read_text())
  episodes = [
    json.loads(line) for line in (out / "meta/episodes.jsonl").read_text().splitlines()
  ]
  assert info["skipped_short_segments"] == [["000", 0]]
  assert [r["split"] for r in episodes] == ["train", "val"]
  stride = 30 // fps
  assert (info["video_stride"], info["fps"]) == (stride, fps)
  assert info["features"][wb.VIDEO_KEY]["info"]["video.fps"] == 30
  cfg = yaml.safe_load((out / "deco.yaml").read_text())
  assert cfg["model"]["img_size"] == cfg["img"]["img_size"] == fmt.shape[:2]
  assert cfg["data"]["reader"]["image_shape"] == fmt.shape
  for i, ep in enumerate(episodes):
    path, video = portable.paths(out, info, i)
    assert video.samefile(portable.paths(root, meta, i + 1)[1])
    table = pq.read_table(path)
    rows = np.arange(0, ep["video_frames"], stride)[:-3]
    assert ep["windows"] == len(rows) - 1
    np.testing.assert_array_equal(table["video_frame_index"], rows)
    np.testing.assert_array_equal(table["source_image_row"], rows + 10)
    np.testing.assert_allclose(table["capture_time_s"], 2 + rows / 30)
    np.testing.assert_allclose(table["timestamp"], rows / 30)
    act = np.array(table["action.chunk"].to_pylist())
    np.testing.assert_allclose(act[-1, :, 0], np.arange(1, 4) * stride)
    assert ("observation.state" in table.column_names) == bool(fields)
    if "opening" in fields:
      hist = np.array(table["observation.state.history"].to_pylist())
      np.testing.assert_allclose(hist[-1, :, -1], rows[-2:] / ep["video_frames"])


def test_video_copy_when_hardlink_unavailable(tmp_path, monkeypatch):
  source = tmp_path / "original"
  target = tmp_path / "new" / "target"
  source.write_bytes(b"do not transcode")

  def fail(*_args):
    raise OSError(errno.EXDEV, "cross device")

  monkeypatch.setattr(Path, "hardlink_to", fail)
  portable.link_video(source, target)
  assert target.read_bytes() == source.read_bytes()
  assert not target.samefile(source)


@pytest.mark.parametrize("fmt", FORMATS)
def test_workbench_uses_selected_mother_without_state_or_resplitting(
  tmp_path, monkeypatch, fmt
):
  from scripts.process_workbench.training_export_settings import builtin_recipe

  training = tmp_path / "single/training"
  root = training / "meta"
  source = frame_source(root, [21, 25, 29], fmt)
  frame_source(training / "meta_v2", [50])
  monkeypatch.setattr(wb, "Recording", lambda *_: pytest.fail("unexpected RRD access"))
  monkeypatch.setattr(wb, "batch_rows", lambda *_: pytest.fail("unexpected rescan"))
  (tmp_path / "excluded_trials_after_processing.csv").write_text("trial\n001\n")
  recipe = dict(
    builtin_recipe("openpi · 末端相对 H16"),
    fps=15,
    horizon=3,
    history_steps=2,
    states=[],
  )
  opts = dict(source="meta", recipes=[recipe, builtin_recipe("DECO · 逐帧 TCP")])
  preview = wb.preview(tmp_path, opts)
  counts = preview["counts"]
  assert f"{fmt.size}x{fmt.size}" in preview["directory"]
  assert counts[0]["windows"] == 27
  assert counts[0]["frames"] == 30
  assert counts[1]["frames"] == 75
  dest, outputs = wb.export(tmp_path, {}, opts, training, lambda *_: None)
  assert dest.name == preview["directory"]
  assert json.loads((dest / "export.json").read_text())["split"] == {
    "000": "train",
    "001": "train",
    "002": "val",
  }
  for i, (name, output) in enumerate(outputs.items()):
    assert output["windows"] == counts[i]["windows"]
    info = json.loads((dest / name / "meta/info.json").read_text())
    assert info["export_settings"]["width"] == fmt.size
    assert info["features"][wb.VIDEO_KEY]["shape"] == fmt.shape
    assert info["source_mother"] == "meta"
    assert info["fps"] == (15 if i == 0 else 30)
    assert info["total_frames"] == counts[i]["frames"]
    assert ("frame_format" in info) == bool(i)
    assert portable.paths(dest / name, info, 0)[1].samefile(
      portable.paths(root, source, 0)[1]
    )


def test_training_never_falls_back_to_reconstruction(tmp_path):
  from scripts.process_workbench.training_export_settings import builtin_recipe

  recipe = builtin_recipe("openpi · 末端相对 H16")
  for name in ("", "../meta", "meta_v2"):
    opts = dict(source=name, recipes=[recipe])
    with pytest.raises(ValueError, match="母集"):
      wb.preview(tmp_path, opts)
    with pytest.raises(ValueError, match="母集"):
      wb.export(
        tmp_path,
        {"build": "ignored"},
        opts,
        tmp_path / "single/training",
        lambda *_: None,
      )


@pytest.mark.parametrize("version", [LEGACY.version, "unknown"])
def test_inconsistent_meta_rejected(tmp_path, version):
  frame_source(tmp_path, [20], CURRENT)
  path = tmp_path / "config/info.json"
  info = json.loads(path.read_text())
  path.write_text(json.dumps(dict(info, meta_format=version)))
  with pytest.raises(ValueError, match="母集格式"):
    portable.load_source(tmp_path)


def test_failed_upgrade_retains_only_validated_states(tmp_path, monkeypatch):
  from scripts.process_workbench import meta_states as ms
  from scripts.process_workbench.training_export_settings import mother_recipe

  rows = {}
  for n in ("001", "002", "003"):
    path = tmp_path / n / ms.layer(LEGACY) / "trial.rrd"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"old")
    rows[n] = dict(trial=n, state_rrd=str(path))
  training = tmp_path / "training"
  (tmp_path / "parameters.txt").write_text("state_boundary=audio\n")
  opts = dict(
    mother=True,
    recipes=[mother_recipe()],
    task="test",
    prompt="test",
    split_file="",
    validation_percent=10,
  )
  monkeypatch.setattr(wb, "batch_rows", lambda *_a, **_kw: (rows, {}))
  monkeypatch.setattr(wb, "tool_transforms", lambda: (None, None, None))
  calls = []
  account = dict.fromkeys(ms.PROVENANCE, ["same"])
  times = np.arange(3)

  def inspect(path, row, fmt):
    ts = times + (1 if path.read_bytes() == b"misaligned" else 0)
    return account, ts, times, times

  def generate(layout, row, state, stage):
    calls.append(row["trial"])
    path = stage / "trial.rrd"
    path.write_bytes(b"misaligned" if calls == ["001", "002"] else b"new")
    return path

  monkeypatch.setattr(ms, "inspect_state", inspect)
  monkeypatch.setattr(ms, "generate", generate)
  with pytest.raises(ValueError, match="002.*时间轴"):
    wb.export(tmp_path, dict(build=str(tmp_path)), opts, training, lambda *_: None)
  assert not list(training.iterdir())
  assert calls == ["001", "002"]
  assert len(list(tmp_path.glob(f"*/{ms.layer(CURRENT)}/*.rrd"))) == 1
  prepared = ms.prepare_images(tmp_path, rows, lambda *_: None)
  assert calls == ["001", "002", "002", "003"]
  assert all(p.read_bytes() == b"new" for p in prepared.values())
  assert all(Path(row["state_rrd"]).read_bytes() == b"old" for row in rows.values())
  mixed = dict(rows, **{"002": dict(rows["002"], state_rrd=str(prepared["002"]))})
  assert ms.prepare_images(tmp_path, mixed, lambda *_: None) == prepared
  assert len(calls) == 4


def test_online_portable_export_reselects_causal_frames(tmp_path):
  """A legacy mother may point into the future. Keep its original audit records."""
  import pyarrow as pa

  root, out = tmp_path / "meta", tmp_path / "training"
  info = frame_source(root, [4])
  episodes = root / "config/episodes.jsonl"
  episode = json.loads(episodes.read_text())
  episodes.write_text(json.dumps(dict(episode, split="train")) + "\n")
  config = root / "config/info.json"
  source = json.loads(config.read_text())
  source["online"] = dict(sensors=["0013", "0014"], match_policy="capture_nearest")
  config.write_text(json.dumps(source))
  clip = root / "sensors/000"
  clip.mkdir(parents=True)
  (clip / "window.json").write_text('{"start_ns": 100, "stop_ns": 130}')
  (clip / "validity_pi_ns.json").write_text('{"tactile_center_add_ns": 2}')
  (clip / "center_matches.csv").write_text("original nearest matches\n")
  path, video = portable.paths(root, info, 0)
  table = pq.read_table(path).append_column(
    "exposure_center_pi_ns", pa.array([100, 109, 110, 129])
  )
  for sensor, offset in [("0013", 0), ("0014", 1)]:
    folder = clip / f"tactile_{sensor}"
    folder.mkdir()
    (folder / "frames.csv").write_text(
      "frame,pi_ns,error,bytes\n"
      + "".join(
        f"{i},{t + offset},{int(i == 3)},100\n"
        for i, t in enumerate([90, 98, 108, 118, 128])
      )
    )
    table = table.append_column(f"frame_{sensor}", pa.array([1, 2, 2, 4]))
    table = table.append_column(
      f"center_pi_ns_{sensor}", pa.array([100, 110, 110, 130])
    )
  pq.write_table(table, path)
  subprocess.run(
    [
      sys.executable,
      root / "tools/export.py",
      "--preset",
      "DECO · 逐帧 TCP",
      "--output",
      out,
    ],
    cwd=tmp_path,
    env=dict(os.environ, PYTHONPATH=""),
    check=True,
  )
  exported = json.loads((out / "meta/info.json").read_text())
  assert exported["online"]["match_policy"] == "strict_causal"
  assert exported["features"]["tactile_valid_0014"]["dtype"] == "bool"
  target, target_video = portable.paths(out, exported, 0)
  result = pq.read_table(target)
  assert result["frame_0013"].to_pylist() == [1, 1, 2, 2]
  assert result["center_pi_ns_0013"].to_pylist() == [100, 100, 110, 110]
  assert result["frame_0014"].to_pylist() == [None, 1, 1, 2]
  assert result["center_pi_ns_0014"].to_pylist() == [None, 101, 101, 111]
  assert result["tactile_valid_0014"].to_pylist() == [False, True, True, True]
  assert result["frame_index"].equals(table["frame_index"])
  assert target_video.read_bytes() == video.read_bytes()
  assert pq.read_table(path).equals(table)
  assert (out / "sensors/000/center_matches.csv").read_text() == (
    clip / "center_matches.csv"
  ).read_text()
  # Re-exporting a new causal snapshot is idempotent, including nullable fields.
  assert portable.align_online_table(result, clip, exported["online"]).equals(result)


@pytest.mark.parametrize(
  "frames", ["0,10,0,1\n1,10,0,1", "0,10,0,1\n2,11,0,1", "0,10,1,1", "0,10,0,0"]
)
def test_causal_rejects_invalid_index_or_no_usable_frames(tmp_path, frames):
  from scripts.process_workbench.tactile_alignment import causal_columns

  folder = tmp_path / "tactile_0013"
  folder.mkdir()
  (folder / "frames.csv").write_text("frame,pi_ns,error,bytes\n" + frames)
  with pytest.raises(ValueError, match="触觉"):
    causal_columns(tmp_path, ["0013"], np.array([15]), dict(start_ns=0, stop_ns=20), 2)

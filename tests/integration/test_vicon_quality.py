"""Vicon training grades follow trial identity through both export stages."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from scripts.process_workbench import meta_export, vicon_quality, vicon_report
from scripts.process_workbench import workbench_training as wb
from scripts.process_workbench.training_export_settings import builtin_recipe

from tests.unit.test_meta_export import frame_source


@pytest.mark.parametrize(
  "scale,p90,expected",
  [
    (0.95, 15, "high"),
    (1.05, 15, "high"),
    (0.90, 20, "usable"),
    (1.10, 20, "usable"),
    (1.066491714, 15.07128, "usable"),
    (1.0, 15.00001, "usable"),
    (1.100001, 10, "review"),
    (0.899999, 1, "review"),
    (1, 20.00001, "review"),
    ("nan", 10, None),
    (1, "inf", None),
    (None, 1, None),
  ],
)
def test_grade(scale, p90, expected):
  assert vicon_quality.grade(dict(scale=scale, p90_mm=p90)) == expected


def scored_state(folder):
  (folder / "reconstruction.csv").write_text(
    "trial,state_rrd\n000,/other\n001,/private/raw\n002,/private/raw\n"
  )
  (folder / "diagnostics.csv").write_text(
    "trial,stage,status,scale,frames,rmse_mm,p50_mm,p90_mm,p99_mm\n"
    "000,holdout,pass,1,40,6,5,8,9\n"
    "001,holdout,scale_rejected,1.10,40,10,9,20,24\n"
    "002,holdout,pass,1,40,6,5,8,9\n"
  )
  result = {
    n: dict(stage="holdout", status=status, full_frames="40")
    for n, status in [("000", "pass"), ("001", "scale_rejected"), ("002", "pass")]
  }
  return dict(score=str(folder), result=result)


def test_match_old_mother_and_filter_before_split(tmp_path):
  state = scored_state(tmp_path)
  rows = {n: dict(state_rrd="/private/raw") for n in state["result"]}
  skipped = {"005": "后处理排除"}
  selected, grades = wb.graded_rows(rows, skipped, state, "accepted")
  assert list(selected) == ["001", "002"]
  assert grades["001"]["vicon_grade"] == "usable"
  assert grades["001"]["vicon_p90_mm"] == 20
  assert skipped == {"005": "后处理排除", "000": "Vicon 等级 · 未评级"}
  assert wb.graded_rows(rows, {}, state, "all")[1]["000"] == {"vicon_grade": None}
  frame_source(tmp_path / "single/training/meta", [23, 24, 25])
  work = tmp_path / "single/workbench"
  work.mkdir()
  (work / "state.json").write_text(json.dumps(state))
  opts = dict(
    source="meta", recipes=[builtin_recipe("DECO · 逐帧 TCP")], vicon_filter="accepted"
  )
  _, (_, episodes) = wb.training_source(tmp_path, opts)
  assert [ep["trial"] for ep in episodes] == ["001", "002"]
  assert episodes[0]["state_rrd_digest"] == hashlib.sha256(b"/private/raw").hexdigest()
  state["result"]["001"]["full_frames"] = "39"
  assert "001" not in vicon_report.snapshot(state)
  with pytest.raises(ValueError, match="没有符合"):
    wb.graded_rows(rows, {}, state, "usable")


def graded_source(root):
  frame_source(root, [21, 22, 23, 24])
  manifest = root / "config/episodes.jsonl"
  episodes = [json.loads(line) for line in manifest.read_text().splitlines()]
  for ep, level in zip(episodes, ["review", "usable", None, "high"], strict=True):
    ep["vicon_grade"] = level
  manifest.write_text("".join(json.dumps(ep) + "\n" for ep in episodes))


@pytest.mark.parametrize("preset", ["DECO · 逐帧 TCP", "openpi · 末端相对 H16"])
def test_filtered_preview_and_export(tmp_path, preset):
  training = tmp_path / "single/training"
  root = training / "meta"
  graded_source(root)
  opts = dict(source="meta", recipes=[builtin_recipe(preset)], vicon_filter="accepted")
  preview = wb.preview(tmp_path, opts)
  assert preview["eligible"] == 2
  assert set(preview["skipped"]) == {"000", "002"}
  dest, _ = wb.export(tmp_path, {}, opts, training, lambda *_: None)
  info = json.loads((dest / "meta/info.json").read_text())
  assert info["vicon_filter"] == "accepted"
  assert info["total_frames"] == preview["counts"][0]["frames"]
  assert info["splits"] == {"train": "0:1", "val": "1:2"}
  entries = [
    json.loads(line) for line in (dest / "meta/episodes.jsonl").read_text().splitlines()
  ]
  assert [ep["vicon_grade"] for ep in entries] == ["usable", "high"]
  start = 0
  for i, original in enumerate([1, 3]):
    assert entries[i]["episode_index"] == i
    path, video = meta_export.paths(dest, info, i)
    assert video.read_bytes() == f"identical video {original}".encode()
    table = pq.read_table(path)
    assert set(table["episode_index"].to_pylist()) == {i}
    assert table["index"].to_pylist() == list(range(start, start + len(table)))
    assert set(table["trial"].to_pylist()) == {f"{original:03d}"}
    start += len(table)
  with pytest.raises(ValueError, match="没有训练试次"):
    wb.preview(tmp_path, dict(opts, vicon_filter="high"))
  assert wb.preview(tmp_path, dict(opts, vicon_filter="all"))["eligible"] == 4


def test_portable_filter(tmp_path):
  root, out = tmp_path / "meta", tmp_path / "out"
  graded_source(root)
  subprocess.run(
    [
      sys.executable,
      root / "tools/export.py",
      "--output",
      out,
      "--preset",
      "DECO · 逐帧 TCP",
      "--vicon-filter",
      "usable",
    ],
    cwd=tmp_path,
    env=dict(os.environ, PYTHONPATH=""),
    check=True,
  )
  assert json.loads((out / "meta/episodes.jsonl").read_text())["trial"] == "001"


def test_online_sensor_subset(tmp_path, monkeypatch):
  from scripts.process_workbench import workbench_jobs as jobs

  training = tmp_path / "single/training"
  root = training / "meta"
  graded_source(root)
  config = root / "config/info.json"
  info = json.loads(config.read_text())
  profiles = {f"{i:03d}": {} for i in range(4)}
  info["online"] = dict(
    xense=dict(by_trial=profiles, missing_zero_trials=["000", "001"]),
    x3_profile=dict(by_trial=profiles),
  )
  config.write_text(json.dumps(info))
  (root / "tools/xense_reference.py").touch()
  for n in profiles:
    (root / "sensors" / n).mkdir(parents=True)
  monkeypatch.setattr(meta_export, "align_online_table", lambda table, *_: table)
  opts = dict(
    source="meta", recipes=[builtin_recipe("DECO · 逐帧 TCP")], vicon_filter="accepted"
  )
  # A training job only needs its mother snapshot, even after archival media move.
  run = tmp_path / "single/workbench/test"
  run.mkdir(parents=True)
  (run / "config.json").write_text(json.dumps(dict(jobs.DEFAULT, online=True)))
  (run / "export_options.json").write_text(json.dumps(opts))
  job = jobs.Job(tmp_path, run, None)
  job.execute("export")
  dest = Path(job.state["training_export"])
  assert {p.name for p in (dest / "sensors").iterdir()} == {"001", "003"}
  online = json.loads((dest / "meta/info.json").read_text())["online"]
  assert online["xense"]["missing_zero_trials"] == ["001"]
  for field in ("xense", "x3_profile"):
    assert set(online[field]["by_trial"]) == {"001", "003"}
  with pytest.raises(ValueError, match="逐帧 TCP"):
    wb.preview(tmp_path, dict(opts, recipes=[builtin_recipe("openpi · 末端相对 H16")]))


def test_grades_in_table_and_online_training_dialog(tmp_path, monkeypatch):
  tk = pytest.importorskip("tkinter")
  from scripts.process_workbench import specialist_workbench as ui
  from scripts.process_workbench import training_export_dialog as dialog

  try:
    root = tk.Tk()
  except tk.TclError:
    pytest.skip("Tk requires a display")
  monkeypatch.setattr(ui, "PREFS", tmp_path / "prefs.json")
  monkeypatch.setattr(dialog, "preset_defaults", builtin_recipe)
  try:
    app = ui.Workbench(root)
    app.ds = tmp_path
    app.cfg = dict(online=True)
    app.state = scored_state(tmp_path)
    app.state["rows"] = [
      dict(trial=n, x3_front=n, recording="", excluded=False)
      for n in ("000", "001", "002", "003")
    ]
    app.metrics, app.diagnostics = ui.score_data(app.state)
    app.view.set(ui.ACCURACY)
    app.render_table()
    assert "grade" in app.table["displaycolumns"]
    assert app.table.set("001", "grade") == "可用"
    assert app.table.set("001", "status") == "尺度超限"
    assert app.table.set("001", "p90") == "20.00"
    assert app.table.set("003", "grade") == "未评级"
    assert "高精度 2" in app.grade_summary["text"]
    graded_source(tmp_path / "single/training/meta")
    picker = dialog.ExportDialog(app)
    assert picker.vars["preset"].get() == "DECO · 逐帧 TCP"
    assert picker.options()["vicon_filter"] == "all"
    picker.vicon_filter.set(vicon_quality.FILTERS["accepted"])
    assert picker.options()["vicon_filter"] == "accepted"
    picker.close()
  finally:
    root.destroy()

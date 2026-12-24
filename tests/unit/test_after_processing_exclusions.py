import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from scripts.utils.after_processing_exclusions import (
  MANIFEST,
  read_exclusions,
  update_exclusions,
)


def test_mark_and_unmark_only_export_membership(tmp_path):
  recorder = tmp_path / "excluded_recordings.csv"
  recorder.write_text("recording\nflight_099.csv\n")
  with ThreadPoolExecutor(2) as pool:
    list(
      pool.map(lambda n: update_exclusions(tmp_path, [n], exclude=True), ["001", "002"])
    )
  update_exclusions(tmp_path, ["002"], exclude=True)
  assert (tmp_path / MANIFEST).read_text().splitlines() == ["trial", "001", "002"]
  update_exclusions(tmp_path, ["001"], exclude=False)
  assert read_exclusions(tmp_path) == {"002"}
  assert recorder.read_text() == "recording\nflight_099.csv\n"
  (tmp_path / MANIFEST).write_text("unexpected\n003\n")
  with pytest.raises(ValueError, match="trial"):
    update_exclusions(tmp_path, ["004"], exclude=True)
  assert (tmp_path / MANIFEST).read_text() == "unexpected\n003\n"


def test_explicit_training_selection_still_skips_marked_trials(tmp_path):
  ds = tmp_path / "dataset"
  scores = ds / "single/reconstruction"
  scores.mkdir(parents=True)
  (scores / "summary.csv").write_text("trial,stage,status\n007,holdout,pass\n")
  (scores / "reconstruction.csv").write_text("trial,state_rrd\n007,unused\n")
  update_exclusions(ds, ["007"], exclude=True)
  script = Path(__file__).resolve().parents[2] / "scripts/construct_training_data.sh"
  out = tmp_path / "training"
  subprocess.run(
    ["bash", script, "--dataset", ds, "--output-dir", out, "--trials", "007"],
    check=True,
  )
  (summary,) = out.glob("run_*/summary.csv")
  with summary.open() as f:
    (row,) = csv.DictReader(f)
  assert (row["trial"], row["status"], row["windows"]) == ("007", "skipped", "0")
  assert not (summary.parent / "trial_007").exists()

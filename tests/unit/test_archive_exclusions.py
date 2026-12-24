from argparse import Namespace

import pytest
from scripts.utils.archive_exclusions import MANIFEST, run


def test_exclude_matched_sources_repeatedly_and_restore_selection(tmp_path):
  source = tmp_path / "recordings/2026-12-13/PnD_2026_1213_01"
  source.mkdir(parents=True)
  ds = tmp_path / "datasets/task"
  raw = ds / "single/raw"
  vicon = raw / "vicon"
  vicon.mkdir(parents=True)
  header = b"recording,recording_date,recording_no\r\n"
  data = header + (
    b"PnD_1213_01_002.csv,20261213,002\r\nPnD_1213_02_003.csv,20261213,003\r\n"
  )
  (source / MANIFEST).write_bytes(data)
  for trial, number in (("065", "002"), ("066", "003")):
    name = f"PnD_1213_01_{number}.csv"
    (source / name).write_text(name)
    (vicon / f"PnD_261213_{trial}.csv").write_text(name)
    folder = raw / f"x3/trial_261213_{trial}"
    folder.mkdir(parents=True)
    for lens in ("00", "10"):
      (folder / f"VID_20261213_143000_{lens}_198.insv").touch()
  args = Namespace(
    action="apply",
    dataset=ds,
    source=source,
    stem="PnD_1213_01",
    date="20261213",
    trials=["065", "066"],
    recording_nos=["002", "003"],
  )
  for _ in range(2):
    assert run(args) == ["066"]
    assert (ds / MANIFEST).read_bytes() == data
    assert not (vicon / "PnD_261213_065.csv").exists()
    assert not (raw / "x3/trial_261213_065").exists()
    assert (source / "PnD_1213_01_002.csv").is_file()
    assert (vicon / "PnD_261213_066.csv").is_file()
    assert len(list((raw / "x3/trial_261213_066").glob("*.insv"))) == 2
  args.action, args.source = "kept", None
  assert run(args) == ["066"]
  (source / MANIFEST).write_bytes(header)
  args.action, args.source = "apply", source
  assert run(args) == ["065", "066"]
  assert (ds / MANIFEST).read_bytes() == header


def test_conflict_stops_before_either_side_is_removed(tmp_path):
  ds, source = tmp_path / "dataset", tmp_path / "recorder"
  source.mkdir()
  folder = ds / "single/raw/x3/trial_261211_031"
  folder.mkdir(parents=True)
  vicon = ds / "single/raw/vicon"
  vicon.mkdir()
  (source / MANIFEST).write_text(
    "recording,recording_date,recording_no\nPnD_261211_031.csv,20261211,031\n"
    "PnD_261211_032.csv,20261211,032\n"
  )
  for number in ("031", "032"):
    name = f"PnD_261211_{number}.csv"
    (source / name).write_text(name)
    (vicon / name).write_text(name if number == "031" else "wrong take")
  args = Namespace(
    action="apply",
    dataset=ds,
    source=source,
    stem="PnD_261211",
    date="20261211",
    trials=["031", "032"],
    recording_nos=None,
  )
  with pytest.raises(ValueError, match="不匹配"):
    run(args)
  assert folder.exists() and len(list(vicon.iterdir())) == 2
  assert not (ds / MANIFEST).exists()

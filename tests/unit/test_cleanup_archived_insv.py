import os

import pytest
from scripts.utils.cleanup_archived_insv import cleanup

NAMES = ["VID_20261211_123456_00_131.insv", "VID_20261211_123456_10_131.insv"]


def setup_pair(tmp):
  home, disk, sd = (tmp / name for name in ("home", "data", "SD"))
  ds = disk / "dataset"
  archive = ds / "single/raw/x3/trial_261211_031"
  archive.mkdir(parents=True)
  home.mkdir()
  sd.mkdir()
  sources = [home, ds / "single/raw", sd, archive]
  for name in NAMES:
    (archive / name).write_bytes(name.encode())
    os.link(archive / name, sources[1] / name)
    for directory in [home, sd]:
      (directory / name).write_bytes(name.encode())
  return ds, sources, {home: home.stat().st_dev, disk: disk.stat().st_dev}


def test_verified_pair_cleans_all_local_copies_and_preserves_sd_and_archive(tmp_path):
  ds, sources, volumes = setup_pair(tmp_path)
  home, staging, sd, archive = sources
  card_alias = home / "camera"
  card_alias.symlink_to(sd, target_is_directory=True)
  other = home / "other.insv"
  other.write_bytes(b"unrelated")
  assert cleanup(ds, "261211", ["031"], sources + [card_alias], volumes) == 4
  for name in NAMES:
    assert (archive / name).read_bytes() == (sd / name).read_bytes() == name.encode()
    assert not (home / name).exists() and not (staging / name).exists()
  assert other.exists()
  assert cleanup(ds, "261211", ["031"], sources, volumes) == 0


@pytest.mark.parametrize("problem", ["conflict", "missing lens", "archive symlink"])
def test_failed_pair_keeps_both_local_sources(tmp_path, problem):
  ds, sources, volumes = setup_pair(tmp_path)
  home, staging, sd, archive = sources
  if problem == "conflict":
    (home / NAMES[1]).write_bytes(b"X" * len(NAMES[1]))
  else:
    (archive / NAMES[1]).unlink()
    if problem == "archive symlink":
      (archive / NAMES[1]).symlink_to(sd / NAMES[1])
  with pytest.raises(ValueError):
    cleanup(ds, "261211", ["031"], sources, volumes)
  assert all(
    (directory / name).exists() for directory in [home, staging, sd] for name in NAMES
  )


def test_foreign_device_under_local_root_is_protected(tmp_path):
  ds, sources, volumes = setup_pair(tmp_path)
  home = sources[0]
  volumes[home] = home.stat().st_dev + 1
  assert cleanup(ds, "261211", ["031"], sources, volumes) == 2
  assert all((home / name).is_file() for name in NAMES)


def test_late_conflict_preserves_verified_sources_from_earlier_trial(tmp_path):
  ds, sources, volumes = setup_pair(tmp_path)
  home, staging, _, first = sources
  second = first.with_name("trial_261211_032")
  second.mkdir()
  for name in NAMES:
    new = name.replace("131.insv", "132.insv")
    (second / new).write_text(new)
    (home / new).write_text("conflict")
  with pytest.raises(ValueError, match="内容不同"):
    cleanup(ds, "261211", ["031", "032"], sources, volumes)
  assert all((d / name).exists() for d in [home, staging] for name in NAMES)

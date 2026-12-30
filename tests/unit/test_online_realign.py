"""The local-realignment reader can only share a clip's own retained media."""

import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from scripts.process_workbench import online_archive as online
from scripts.process_workbench import online_realign as local

from .test_online_archive import FIRST


@pytest.fixture
def linked(tmp_path):
  common, _ = online.validators()
  raw = tmp_path / online.RAW / FIRST
  key = "001/tactile_0013/samples.mjpg"
  source = tmp_path / "review" / FIRST / key
  source.parent.mkdir(parents=True)
  source.write_bytes(b"image")
  path = raw / key
  path.parent.mkdir(parents=True)
  path.symlink_to(os.path.relpath(source, path.parent))
  return common, raw, key, source, path


def test_pinned_reference_is_local_only(linked):
  common, raw, key, source, path = linked
  before = local.snapshot(raw, {key: source}, common)
  assert before[key][0] == 5
  with pytest.raises(ValueError):
    common.tree(raw)
  source.write_bytes(b"new image")
  assert local.snapshot(raw, {key: source}, common) != before
  path.unlink()
  path.symlink_to(source)
  with pytest.raises(ValueError, match="原片指向错误"):
    local.snapshot(raw, {key: source}, common)


def test_wrong_clip_and_extra_link_are_rejected(linked):
  common, raw, key, source, path = linked
  with pytest.raises(ValueError, match="原片指向错误"):
    local.snapshot(raw, {key: source.parent / "other.mjpg"}, common)
  (raw / "session.json").symlink_to(source)
  with pytest.raises(ValueError, match="不允许链接"):
    local.snapshot(raw, {key: source, "session.json": source}, common)


def test_no_indirect_reference(linked):
  common, raw, key, source, path = linked
  target = source.with_suffix(".bak")
  source.rename(target)
  source.symlink_to(target.name)
  with pytest.raises(ValueError, match="不允许链接"):
    local.snapshot(raw, {key: source}, common)


@pytest.mark.parametrize("action", ["archive", "clean_online"])
def test_never_cleanup_reprocessed_media(action, tmp_path):
  job = SimpleNamespace(
    ds=tmp_path, state={}, cfg=dict(local_realign=True, batch=FIRST), progress=Mock()
  )
  with pytest.raises(ValueError, match="不能重复归档或清理原件"):
    online.execute(job, action)

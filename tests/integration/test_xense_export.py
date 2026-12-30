"""Xense raw zero references must survive a portable mother export."""

import json
import struct
import zlib

import numpy as np
import pytest
from scripts.process_workbench import online_mother as mother
from scripts.process_workbench import xense_reference as xense
from scripts.process_workbench.image_config import SD57_MODE

WINDOW = dict(mode=SD57_MODE, start_ns=100, stop_ns=200)
SERIALS = ["GSPS01A49A0013", "GSPS01A49A0014"]


def make_clip(tmp_path, serials=SERIALS):
  clip = tmp_path / "source/001"
  (clip / "x3").mkdir(parents=True)
  dest = tmp_path / "sensors/001"
  dest.mkdir(parents=True)
  capture = dict(start_ns=100, stop_ns=200, timing=dict(zero_version="v1", zero_ns=90))
  (clip / "x3/capture.json").write_text(json.dumps(capture))
  doc = json.dumps(
    dict(version="v1", stamp=90, session="source", serials=serials)
  ).encode()
  payload = doc + b"".join(bytes([int(s[-2:]), 2, 3]) * (480 * 640) for s in serials)
  header = struct.pack("<4sII", b"UZP1", len(doc), zlib.crc32(payload))
  (clip / "zero.bin").write_bytes(header + payload)
  return clip, dest


def test_xense_portable_reference(tmp_path):
  clip, dest = make_clip(tmp_path, SERIALS[::-1])
  mother.snapshot_xense(clip, dest, WINDOW)
  for name in ("zero.bin", "x3/capture.json"):
    assert (dest / name).read_bytes() == (clip / name).read_bytes()
    (clip / name).unlink()
  info = mother.xense_info(tmp_path, [{"trial": "001"}] * 2)
  assert info["missing_zero_trials"] == []
  for serial in SERIALS:
    channel = serial[-4:]
    model, sn, ref = xense.load_reference(dest, channel)
    assert (model, sn) == ("GSPS01", serial)
    assert info["sensors"][channel] == {"model": model, "serial_number": sn}
    assert ref.shape == (480, 640, 3) and ref.dtype == np.uint8
    assert ref.flags.c_contiguous and ref.flags.writeable
    np.testing.assert_array_equal(ref[0, 0], [int(channel), 2, 3])


@pytest.mark.parametrize(
  "error", ["missing", "crc", "version", "stamp", "window", "capture", "serial"]
)
def test_inconsistent_xense_rejected(tmp_path, error):
  serials = [SERIALS[0], "GSPS01A49A0015"] if error == "serial" else SERIALS
  clip, dest = make_clip(tmp_path, serials)
  zero = clip / "zero.bin"
  capture = clip / "x3/capture.json"
  record = json.loads(capture.read_bytes())
  if error == "missing":
    zero.unlink()
  elif error == "crc":
    zero.write_bytes(zero.read_bytes()[:-1] + b"x")
  elif error == "capture":
    capture.unlink()
  else:
    if error == "version":
      record["timing"]["zero_version"] = "v2"
    elif error == "stamp":
      record["timing"]["zero_ns"] += 1
    elif error == "window":
      record["stop_ns"] += 1
    capture.write_text(json.dumps(record))
  with pytest.raises(ValueError, match=r"zero\.bin|capture\.json"):
    mother.snapshot_xense(clip, dest, WINDOW)


def test_legacy_and_usb(tmp_path):
  clip, dest = make_clip(tmp_path)
  (clip / "x3/capture.json").unlink()
  mother.snapshot_xense(clip, dest, {})
  assert xense.load_reference(dest, "0014")[1] == SERIALS[1]
  (clip / "zero.bin").unlink()
  legacy = dest.with_name("002")
  legacy.mkdir()
  mother.snapshot_xense(clip, legacy, {})
  with pytest.raises(ValueError, match="没有采集时的空载参考"):
    xense.load_reference(legacy, "0014")
  summary = mother.xense_info(tmp_path, [{"trial": "001"}, {"trial": "002"}])
  assert summary["missing_zero_trials"] == ["002"]
  assert summary["by_trial"]["002"] == {}
  assert summary["by_trial"]["001"]["0014"]["serial_number"] == SERIALS[1]


def test_bundled_reference_reader(tmp_path):
  import re
  import runpy

  from scripts.process_workbench import workbench_training as wb
  from scripts.process_workbench.generate_tactile import OUTPUTS
  from scripts.process_workbench.meta_package import bundle

  clip, dest = make_clip(tmp_path)
  mother.snapshot_xense(clip, dest, WINDOW)
  bundle(tmp_path, wb.TEMPLATE, wb.ROOT, calibrated=False)
  requirements = (tmp_path / "tools/requirements.txt").read_text().splitlines()
  assert "xensesdk==2.4.1" in requirements
  assert "opencv-python>=4.8" in requirements
  assert not any("opencv-python-headless" in r for r in requirements)
  manifest = (tmp_path / "SHA256SUMS").read_text()
  assert "  tools/requirements.txt\n" in manifest
  for name in ("zero.bin", "x3/capture.json", "xense.json"):
    assert f"  sensors/001/{name}\n" in manifest
  assert "  tools/xense_reference.py\n" in manifest
  readme = (tmp_path / "README.md").read_text()
  assert readme.count("(TACTILE.md)") == 1 and "xensesdk" not in readme
  guide = (tmp_path / "TACTILE.md").read_text()
  assert "  TACTILE.md\n" in manifest
  assert set(re.findall(r"^### (\w+)$", guide, re.M)) == set(OUTPUTS)
  for name in OUTPUTS:
    image = f"tactile_examples/{name}.png"
    section = guide.split(f"### {name}\n", 1)[1].split("\n##", 1)[0]
    assert f"(#{name})" in guide and f"]({image})" in section
    assert (tmp_path / image).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert f"  {image}\n" in manifest
  load = runpy.run_path(str(tmp_path / "tools/xense_reference.py"))["load_reference"]
  assert load(dest, "0013")[:2] == ("GSPS01", SERIALS[0])


def test_no_tactile_bundle_keeps_headless_opencv(tmp_path):
  from scripts.process_workbench import workbench_training as wb
  from scripts.process_workbench.meta_package import bundle

  bundle(tmp_path, wb.TEMPLATE, wb.ROOT, calibrated=False)
  requirements = (tmp_path / "tools/requirements.txt").read_text().splitlines()
  assert "opencv-python-headless>=4.8" in requirements
  assert "TACTILE" not in (tmp_path / "README.md").read_text()
  assert not (tmp_path / "TACTILE.md").exists()
  assert not (tmp_path / "tactile_examples").exists()
  assert not any(r.startswith(("opencv-python>", "xensesdk")) for r in requirements)


def test_tactile_cache_and_alignment(tmp_path, monkeypatch):
  import pickle

  import pyarrow as pa
  import pyarrow.parquet as pq
  from scripts.process_workbench import generate_tactile as gen
  from scripts.process_workbench import workbench_training as wb
  from scripts.process_workbench.meta_package import bundle
  from scripts.process_workbench.tactile_reader import TactileReader

  clip, dest = make_clip(tmp_path)
  mother.snapshot_xense(clip, dest, WINDOW)
  (dest / "window.json").write_text(json.dumps(WINDOW))
  (dest / "validity_pi_ns.json").write_text('{"tactile_center_add_ns": 2}')
  cfg = tmp_path / "config"
  cfg.mkdir()
  info = dict(
    online=dict(sensors=["0013", "0014"]),
    chunks_size=10,
    data_path="ep_{episode_index}.parquet",
  )
  (cfg / "info.json").write_text(json.dumps(info))
  (cfg / "episodes.jsonl").write_text('{"trial":"001","episode_index":0}\n')
  row = dict(trial="001", exposure_center_pi_ns=143)
  for sensor in info["online"]["sensors"]:
    stream = dest / f"tactile_{sensor}"
    stream.mkdir()
    (stream / "samples.mjpg").write_bytes(b"unused")
    (stream / "frames.csv").write_text(
      "frame,pi_ns,offset,bytes,error\n0,90,0,1,0\n1,98,1,1,0\n2,120,2,1,1\n3,140,3,1,0\n4,198,4,1,0\n"
    )
    row.update(
      {
        f"frame_{sensor}": 3,
        f"center_pi_ns_{sensor}": 142,
        f"tactile_valid_{sensor}": True,
      }
    )
  pq.write_table(pa.Table.from_pylist([row]), tmp_path / "ep_0.parquet")
  bundle(tmp_path, wb.TEMPLATE, wb.ROOT, calibrated=False)
  for filename in ("generate_tactile.py", "tactile_reader.py", "tactile.yaml"):
    assert f"  tools/{filename}\n" in (tmp_path / "SHA256SUMS").read_text()
  calls = []

  def fake_solve(path, model, reference, rows, features):
    calls.append(list(features))
    for frame, ns, *_ in rows:
      vals = dict(
        wrench=np.full(6, frame, dtype=float), depth=np.full((4, 3), ns, dtype=float)
      )
      yield {k: vals[k] for k in features}

  monkeypatch.setattr(gen, "solve", fake_solve)
  monkeypatch.setattr(gen, "version", lambda _name: "2.4.1")
  args = [
    "--root",
    str(tmp_path),
    "--trials",
    "001",
    "--depth-size",
    "2",
    "2",
    "--features",
    "wrench",
  ]
  gen.main(args)
  gen.main(args + ["depth"])
  gen.main(args + ["depth", "--verify"])
  assert calls == [["wrench"], ["wrench"], ["depth"], ["depth"]]
  reader = TactileReader(tmp_path, ["wrench", "depth"], verify=True)
  out = reader.read_row(row, history_steps=3)
  assert out["wrench"].shape == (3, 2, 6)
  assert out["depth"].shape == (3, 2, 2, 2)
  assert out["valid"][:, 0].tolist() == [False, True, True]
  assert out["frame"][:, 1].tolist() == [-1, 1, 3]
  assert out["depth"][:, 0, 0, 0].tolist() == [0, 100, 142]
  assert not reader.read_at("001", 99)["valid"].any()
  assert reader.read_at("001", 141)["frame"].tolist() == [[1, 1]]
  assert reader.read_at("001", 142)["frame"].tolist() == [[3, 3]]
  assert not pickle.loads(pickle.dumps(reader))._streams
  with pytest.raises(ValueError, match="错位"):
    reader.read_row(dict(row, exposure_center_pi_ns=141))
  with pytest.raises(ValueError, match="错位"):
    reader.read_row(dict(row, frame_0014=2))
  with pytest.raises(ValueError, match="参数"):
    gen.main(args + ["--fps", "30"])
  gen.main(args + ["--fps", "30", "--version", "x3"])
  assert TactileReader(tmp_path, {"wrench": "x3"}).stream("001", "0014")[
    0
  ].tolist() == [3]
  with pytest.raises(ValueError, match="特征帧"):
    TactileReader(tmp_path, {"wrench": "x3", "depth": "v1"}).read_row(row)
  path = tmp_path / "tactile_features/wrench/v1/001/0014/values.npy"
  with path.open("r+b") as f:
    f.seek(-1, 2)
    f.write(b"\xff")
  with pytest.raises(ValueError, match="SHA-256"):
    gen.main(args + ["--verify"])

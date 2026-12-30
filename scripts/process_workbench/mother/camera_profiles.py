"""Resolve only reviewed states. No calibration guesses by camera model."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from ..vision.fov import REAR, Camera
from ..vision.image_config import VERSION


def profiles(rows, episodes, size):
  from specialist_dataset.read import read_lens

  devices, trials = {}, {}
  for ep in episodes:
    trial = ep["trial"]
    state = Path(rows[trial]["state_rrd"])
    digest = hashlib.sha256(str(state).encode()).hexdigest()
    if digest != ep["state_rrd_digest"]:
      raise ValueError(f"试次 {trial} 和原始 state 不匹配")
    if trial in trials:
      continue
    base = (
      state.parents[1 if rows[trial].get("state_boundary") == "online" else 2]
      / "base"
      / state.name
    )
    serial = base.stem.rsplit("_", 1)[-1]
    params = read_lens(base, "cam00", REAR, size).params
    profile = asdict(Camera(serial, size, REAR, params))
    key = hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest()
    devices[key] = profile
    trials[trial] = dict(key=key, state_rrd_digest=digest)
  return dict(version=VERSION, devices=devices, trials=trials)

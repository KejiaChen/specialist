"""Portable trial grades, independent of the stricter Vicon pairing check."""

import math

LABELS = {"high": "高精度", "usable": "可用", "review": "需复核"}
FILTERS = {
  "all": "不限等级（含未评级）",
  "accepted": "高精度 + 可用",
  "high": "仅高精度",
  "usable": "仅可用",
  "review": "仅需复核",
}
RULES = {
  "high": {"scale": [0.95, 1.05], "p90_mm": 15},
  "usable": {"scale": [0.90, 1.10], "p90_mm": 20},
}


def grade(row):
  """Compare unrounded values directly, including both interval endpoints."""
  try:
    scale, p90 = float(row["scale"]), float(row["p90_mm"])
  except (KeyError, ValueError, TypeError):
    return None
  if not (0 < scale < math.inf and 0 <= p90 < math.inf):
    return None
  for key, rule in RULES.items():
    lo, hi = rule["scale"]
    if lo <= scale <= hi and p90 <= rule["p90_mm"]:
      return key
  return "review"


def selected(key, level):
  if key not in FILTERS:
    raise ValueError("未知的 Vicon 等级筛选条件")
  if key == "all":
    return True
  if key == "accepted":
    return level in ("high", "usable")
  return level == key


def filter_episodes(source, key):
  """Keep original indices for reading the source, reindex only in the writer."""
  info, episodes = source
  if key == "all":
    return source
  kept, skipped = [], dict(info.get("skipped_trials", {}))
  levels = {}
  for ep in episodes:
    trial = ep["trial"]
    level = ep.get("vicon_grade")
    if level not in (*LABELS, None) or levels.setdefault(trial, level) != level:
      raise ValueError(f"试次 {trial} 的 Vicon 等级无效或分段间不一致")
    if selected(key, level):
      kept.append(ep)
    else:
      skipped[trial] = "Vicon 等级 · " + LABELS.get(level, "未评级")
  if not kept:
    raise ValueError("没有符合所选 Vicon 等级的试次，请检查母集评级或更改筛选条件")
  if not any(ep["split"] == "train" for ep in kept):
    raise ValueError("筛选后没有训练试次，请更改筛选条件或母集划分")
  return dict(info, skipped_trials=skipped, vicon_filter=key), kept

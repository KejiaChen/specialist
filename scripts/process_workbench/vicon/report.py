"""Read the workbench's scoring run and match grades to its original state files."""

import hashlib
import json
import sys
from pathlib import Path

from scripts.process_workbench.vicon.quality import grade
from scripts.reconstruction_reports import read_table


def scored_rows(folder):
  ledger = folder / "reconstruction.csv"
  if not ledger.is_file():
    params = dict(
      line.split("=", 1)
      for line in (folder / "parameters.txt").read_text().splitlines()
      if "=" in line
    )
    if not params.get("build"):
      raise ValueError("本次评分缺少重建清单或在线 build 记录")
    ledger = Path(params["build"]) / "reconstruction.csv"
  return read_table(ledger)[1]


def diagnostics(folder):
  """Older offline reports lack diagnostics.csv. Reuse the original scoring window."""
  if (folder / "diagnostics.csv").is_file():
    return read_table(folder / "diagnostics.csv")[1]
  from scripts.process_workbench.visualization.view_vicon import trial_metrics

  builds = scored_rows(folder) if (folder / "reconstruction.csv").is_file() else None
  rows = {}
  for n, result in read_table(folder / "summary.csv")[1].items():
    if result["status"] not in ("pass", "scale_rejected"):
      continue
    try:
      rows[n] = trial_metrics(folder, result, builds[n] if builds is not None else None)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, SystemExit) as exc:
      print(f"{n} 无法评级：{exc}", file=sys.stderr)
  return rows


def valid_row(result, row):
  return (
    result.get("status") in ("pass", "scale_rejected")
    and all(row.get(k) == result.get(k) for k in ("stage", "status"))
    and str(row.get("frames", "")).isdigit()
    and int(row["frames"]) > 0
    and str(row["frames"]) == str(result.get("full_frames", row["frames"]))
    and grade(row) is not None
  )


def verified_rows(state, rows):
  return {
    n: row for n, row in rows.items() if valid_row(state["result"].get(n, {}), row)
  }


def snapshot(state):
  if not state.get("score") or not state.get("result"):
    return {}
  folder = Path(state["score"])
  builds = scored_rows(folder)
  metrics = verified_rows(state, diagnostics(folder))
  out = {}
  for n, row in metrics.items():
    path = builds.get(n, {}).get("state_rrd")
    if path:
      out[n] = dict(
        state_rrd_digest=hashlib.sha256(path.encode()).hexdigest(),
        vicon_grade=grade(row),
        vicon_scale=float(row["scale"]),
        vicon_p90_mm=float(row["p90_mm"]),
        vicon_stage=row["stage"],
      )
  return out


def match(snapshot, trial, digest):
  row = snapshot.get(trial)
  if not row or row["state_rrd_digest"] != digest:
    return {}
  return {k: v for k, v in row.items() if k.startswith("vicon_")}


if __name__ == "__main__":
  print(json.dumps(diagnostics(Path(sys.argv[1])), allow_nan=False))

"""逐试次检查 X3 开始音和结束音，将视频时间轴上的秒数输出为 CSV。"""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

from specialist.loader.audio_markers import video_markers


def inspect_trial(folder: Path) -> dict[str, str]:
  row = {"trial": folder.name}
  try:
    masters = sorted(folder.glob("*_00_*.insv"))
    if len(masters) != 1:
      raise ValueError(f"需要一条 _00_ 原片，找到 {len(masters)} 条")
    row["source"] = masters[0].name
    markers = video_markers(masters[0])
  except (OSError, ValueError, RuntimeError) as exc:
    return {**row, "status": "error", "reason": str(exc)}

  issues = []
  for kind in ("start", "end"):
    times = [m["time_s"] for m in markers if m["type"] == kind]
    row[f"{kind}_s"] = " | ".join(f"{t:.3f}" for t in times)
    if len(times) != 1:
      issues.append(f"{kind} 检出 {len(times)} 个")
  if not issues:
    if markers[0]["type"] != "start" or markers[0]["time_s"] >= markers[1]["time_s"]:
      issues.append("起止顺序无效")
    else:
      row["duration_s"] = f"{markers[1]['time_s'] - markers[0]['time_s']:.3f}"
  return {**row, "status": "review" if issues else "pass", "reason": "，".join(issues)}


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("trials", type=Path, nargs="+", help="包含 _00_ 原片的试次目录")
  args = parser.parse_args()
  writer = csv.DictWriter(
    sys.stdout,
    fieldnames=(
      "trial",
      "source",
      "status",
      "start_s",
      "end_s",
      "duration_s",
      "reason",
    ),
  )
  writer.writeheader()
  counts: Counter[str] = Counter()
  for folder in args.trials:
    row = inspect_trial(folder)
    writer.writerow(row)
    counts[row["status"]] += 1
  print(
    f"共 {len(args.trials)} 条，通过 {counts['pass']}，待复核 {counts['review']}，"
    f"读取错误 {counts['error']}",
    file=sys.stderr,
  )
  return int(counts["error"] > 0)


if __name__ == "__main__":
  sys.exit(main())

"""Stable entry point for scripts.process_workbench.visualization.view_export."""

import sys

if __name__ == "__main__":
  import runpy
  from pathlib import Path

  if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
  runpy.run_module(
    "scripts.process_workbench.visualization.view_export", run_name="__main__"
  )
else:
  from .visualization import view_export as implementation

  sys.modules[__name__] = implementation

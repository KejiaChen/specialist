"""Stable entry point for scripts.process_workbench.mother.upgrade."""

import sys

if __name__ == "__main__":
  import runpy
  from pathlib import Path

  if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
  runpy.run_module("scripts.process_workbench.mother.upgrade", run_name="__main__")
else:
  from .mother import upgrade as implementation

  sys.modules[__name__] = implementation

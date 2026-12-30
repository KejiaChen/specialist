"""Specialist workbench. Old flat imports resolve lazily to the same modules."""

from pathlib import Path

# Keep existing automation working without importing GUI, NumPy or Rerun on startup.
__path__.append(str(Path(__file__).with_name("_compat")))

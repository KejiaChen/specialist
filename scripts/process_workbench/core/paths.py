"""Source-tree locations. Portable mother tools resolve their own siblings."""

from pathlib import Path

WORKBENCH = Path(__file__).resolve().parents[1]
SCRIPTS = WORKBENCH.parent
ROOT = SCRIPTS.parent
WORKSPACE = ROOT.parent
CONFIGS = WORKBENCH / "configs"
TEMPLATES = WORKBENCH / "templates"

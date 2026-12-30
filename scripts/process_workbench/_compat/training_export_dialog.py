import sys

from .ui import training_export_dialog as implementation

sys.modules[__name__] = implementation

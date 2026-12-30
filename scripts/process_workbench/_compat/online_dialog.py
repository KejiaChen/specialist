import sys

from .ui import online_dialog as implementation

sys.modules[__name__] = implementation

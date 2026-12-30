import sys

from .ui import device_dialog as implementation

sys.modules[__name__] = implementation

import sys

from .reconstruction import timing as implementation

sys.modules[__name__] = implementation

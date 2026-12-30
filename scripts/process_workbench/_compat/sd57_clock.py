import sys

from .reconstruction import sd57_clock as implementation

sys.modules[__name__] = implementation

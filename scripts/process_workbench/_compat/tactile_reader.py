import sys

from .tactile import reader as implementation

sys.modules[__name__] = implementation

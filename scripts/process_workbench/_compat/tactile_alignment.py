import sys

from .tactile import alignment as implementation

sys.modules[__name__] = implementation

import sys

from .training import windows as implementation

sys.modules[__name__] = implementation

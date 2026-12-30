import sys

from .core import devices as implementation

sys.modules[__name__] = implementation

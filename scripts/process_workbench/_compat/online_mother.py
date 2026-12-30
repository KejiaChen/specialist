import sys

from .mother import sensors as implementation

sys.modules[__name__] = implementation

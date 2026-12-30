import sys

from .training import settings as implementation

sys.modules[__name__] = implementation

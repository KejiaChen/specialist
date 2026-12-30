import sys

from .training import recipe as implementation

sys.modules[__name__] = implementation

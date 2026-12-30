import sys

from .vicon import quality as implementation

sys.modules[__name__] = implementation

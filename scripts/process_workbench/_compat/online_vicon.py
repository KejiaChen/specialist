import sys

from .vicon import evaluation as implementation

sys.modules[__name__] = implementation

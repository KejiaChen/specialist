import sys

from .vision import fov as implementation

sys.modules[__name__] = implementation

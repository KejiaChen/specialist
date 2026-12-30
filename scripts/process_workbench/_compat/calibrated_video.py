import sys

from .vision import calibrated_video as implementation

sys.modules[__name__] = implementation

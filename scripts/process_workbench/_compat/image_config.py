import sys

from .vision import image_config as implementation

sys.modules[__name__] = implementation

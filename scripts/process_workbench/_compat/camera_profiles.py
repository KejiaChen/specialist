import sys

from .mother import camera_profiles as implementation

sys.modules[__name__] = implementation

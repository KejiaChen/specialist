import sys

from .tactile import xense_reference as implementation

sys.modules[__name__] = implementation

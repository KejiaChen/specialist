import sys

from .mother import package as implementation

sys.modules[__name__] = implementation

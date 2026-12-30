import sys

from .ingestion import pi_transfer as implementation

sys.modules[__name__] = implementation

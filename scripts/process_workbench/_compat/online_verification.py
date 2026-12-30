import sys

from .ingestion import verification as implementation

sys.modules[__name__] = implementation

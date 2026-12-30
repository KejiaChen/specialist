import sys

from .ingestion import offline_archive as implementation

sys.modules[__name__] = implementation

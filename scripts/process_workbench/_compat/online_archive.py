import sys

from .ingestion import online_archive as implementation

sys.modules[__name__] = implementation

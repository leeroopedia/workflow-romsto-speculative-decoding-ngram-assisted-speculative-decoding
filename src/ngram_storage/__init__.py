"""N-gram storage implementations for draft token prediction."""

from .base import INgramStorage
from .one_level import OneLevelNGramStorage
from .multi_level import NGramStorage

__all__ = ["INgramStorage", "OneLevelNGramStorage", "NGramStorage"]

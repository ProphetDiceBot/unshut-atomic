"""
unshut-atomic — Sub-1.2 GB Offline Semantic Encyclopedia (.apack)

Tools to shrink Unshut KPACKv04 libraries (e.g. 9.69 GB English Wikipedia -> ~1.05 GB
APACK002 with zero GPU inference) or stream Wikipedia directly into compact RaBitQ +
Zstd semantic archives searchable completely offline in milliseconds.
"""

from .atomic import (
    AtomicPackBuilder,
    AtomicPackReader,
    AtomicPassage,
    CorpusMacroCodec,
    RaBitQIndex,
    atomic_letter_reduce,
)
from .shrink import (
    AtomicPackV2Reader,
    QueryEmbedder,
    shrink_pack,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AtomicPackBuilder",
    "AtomicPackReader",
    "AtomicPackV2Reader",
    "AtomicPassage",
    "CorpusMacroCodec",
    "QueryEmbedder",
    "RaBitQIndex",
    "atomic_letter_reduce",
    "shrink_pack",
]

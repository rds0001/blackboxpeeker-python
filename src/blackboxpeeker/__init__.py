"""Explain reproducible function calls with named inputs and explicit comparisons."""

from ._api import (
    importance,
    inspect_inputs,
    interactions,
    local_surrogate,
    peek,
    profile,
    sensitivity,
    shapley,
    what_if,
)
from ._result import PeekResult, as_table

__version__ = "0.1.0"
__all__ = [
    "peek",
    "inspect_inputs",
    "shapley",
    "local_surrogate",
    "what_if",
    "profile",
    "sensitivity",
    "interactions",
    "importance",
    "as_table",
    "PeekResult",
]

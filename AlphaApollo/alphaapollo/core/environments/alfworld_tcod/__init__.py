"""ALFWorld prompt primitives used by native TCOD.

The vector environment is intentionally not imported here: prompt/parser tests
and data tooling should not require torch, TextWorld, or ALFWorld to import.
"""

from .prompts import HISTORY_LENGTH, parse_action

__all__ = ["HISTORY_LENGTH", "parse_action"]

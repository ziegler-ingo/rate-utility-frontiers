from __future__ import annotations

from .lib import Array, BooleanArray

def replace_substring(
    strings: Array,
    pattern: str,
    replacement: str,
) -> Array: ...
def match_substring(
    strings: Array,
    pattern: str,
) -> BooleanArray: ...

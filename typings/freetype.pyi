from __future__ import annotations
from typing import Union
import ctypes

FT_LOAD_RENDER: int

class _FT_Bitmap_Internal:
    """Internal FreeType bitmap structure (ctypes)."""

    buffer: ctypes.Array[ctypes.c_ubyte]  # ctypes array of unsigned bytes
    rows: int
    width: int
    pitch: int

class Bitmap:
    """Minimal stub of a Bitmap object covering attributes used in BitMapTextRenderer."""

    _FT_Bitmap: _FT_Bitmap_Internal
    buffer: bytes  # raw 8‑bit grayscale buffer
    width: int
    rows: int
    pitch: int  # number of bytes per row (can be negative, includes padding)

class Advance:
    """Minimal stub of a freetype advance vector."""

    x: int
    y: int

class Glyph:
    """Minimal stub of a freetype.Glyph object covering attributes used in BitMapTextRenderer."""

    bitmap: Bitmap
    bitmap_left: int
    bitmap_top: int
    advance: Advance

class Size:
    """Minimal stub of a freetype.Face.Size object covering attributes used in BitMapTextRenderer."""

    ascender: int
    descender: int
    height: int

class Face:
    """Minimal stub of a freetype.Face object covering attributes used in BitMapTextRenderer."""

    size: Size
    glyph: Glyph

    def __init__(
        self, filepath: Union[str, bytes], index: int | None = ...
    ) -> None: ...
    def set_pixel_sizes(self, *, width: int = ..., height: int = ...) -> None: ...
    def get_char_index(self, char: str) -> int: ...
    def load_glyph(self, glyph_index: int, flags: int = ...) -> None: ...

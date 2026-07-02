from __future__ import annotations

class GlyphInfo:
    """Minimal stub of harfbuzz.GlyphInfo covering attributes used in BitMapTextRenderer."""

    codepoint: int  # glyph ID
    cluster: int  # codepoint index

class GlyphPosition:
    """Minimal stub of harfbuzz.GlyphPosition covering attributes used in BitMapTextRenderer."""

    x_advance: int
    x_offset: int
    y_offset: int

class Face:
    """Font face created from binary font data."""

    def __init__(self, data: bytes, *, index: int | None = ...) -> None: ...

class Font:
    """Font instance bound to a Face.  `scale`/`ppem` are writable attrs in real uharfbuzz."""

    scale: tuple[int, int]
    ppem: tuple[int, int]

    def __init__(self, face: Face) -> None: ...

class Buffer:
    """Shaping buffer used by HarfBuzz."""

    language: str
    script: str
    direction: str

    glyph_infos: list[GlyphInfo]
    glyph_positions: list[GlyphPosition]

    def __init__(self) -> None: ...
    def add_str(self, text: str) -> None: ...

def shape(font: Font, buffer: Buffer) -> None: ...

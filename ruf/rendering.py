import ctypes
from dataclasses import dataclass
from typing import Literal, Union
from collections.abc import Iterator, Iterable

import regex
import numpy as np

import uharfbuzz as hb
import freetype


@dataclass
class LanguageProperties:
    font_path: str
    script: Literal["Latn", "Cyrl", "Hani", "Jpan", "Kore", "Arab", "Deva", "Beng"]
    direction: Literal["ltr", "rtl"] = "ltr"
    language: Literal["c"] = "c"


@dataclass
class WordChunk:
    text: str
    glyphs: list[tuple[hb.GlyphInfo, hb.GlyphPosition]]
    width: int
    has_trailing_whitespace: bool


Language = Literal[
    "en",
    "es",
    "ru",
    "bg",
    "zh",
    "ja",
    "ko",
    "ar",
    "fa",
    "hi",
    "bn",
    "tr",
    "id",
    "sw",
    "uk",
    "sr",
    "kk",
]


LANG_TO_PROPERTIES: dict[str, LanguageProperties] = {
    "en": LanguageProperties(
        font_path="fonts/Noto_Sans/NotoSans-VariableFont_wdth,wght.ttf",
        script="Latn",
        direction="ltr",
    ),
    "es": LanguageProperties(
        font_path="fonts/Noto_Sans/NotoSans-VariableFont_wdth,wght.ttf",
        script="Latn",
        direction="ltr",
    ),
    "ru": LanguageProperties(
        font_path="fonts/Noto_Sans/NotoSans-VariableFont_wdth,wght.ttf",
        script="Cyrl",
        direction="ltr",
    ),
    "bg": LanguageProperties(
        font_path="fonts/Noto_Sans/NotoSans-VariableFont_wdth,wght.ttf",
        script="Cyrl",
        direction="ltr",
    ),
    "zh": LanguageProperties(
        font_path="./fonts/Noto_Sans_SC/static/NotoSansSC-Regular.ttf",
        script="Hani",
        direction="ltr",
    ),
    "ja": LanguageProperties(
        font_path="./fonts/Noto_Sans_JP/static/NotoSansJP-Regular.ttf",
        script="Jpan",
        direction="ltr",
    ),
    "ko": LanguageProperties(
        font_path="./fonts/Noto_Sans_KR/static/NotoSansKR-Regular.ttf",
        script="Kore",
        direction="ltr",
    ),
    "ar": LanguageProperties(
        font_path="fonts/Noto_Sans_Arabic/NotoSansArabic-VariableFont_wdth,wght.ttf",
        script="Arab",
        direction="rtl",
    ),
    "fa": LanguageProperties(
        font_path="fonts/Noto_Sans_Arabic/NotoSansArabic-VariableFont_wdth,wght.ttf",
        script="Arab",
        direction="rtl",
    ),
    "hi": LanguageProperties(
        font_path="fonts/Noto_Sans_Devanagari/NotoSansDevanagari-VariableFont_wdth,wght.ttf",
        script="Deva",
        direction="ltr",
    ),
    "bn": LanguageProperties(
        font_path="fonts/Noto_Sans_Bengali/NotoSansBengali-VariableFont_wdth,wght.ttf",
        script="Beng",
        direction="ltr",
    ),
    # Latin-script languages sharing the Noto Sans Latin font
    "tr": LanguageProperties(
        font_path="fonts/Noto_Sans/NotoSans-VariableFont_wdth,wght.ttf",
        script="Latn",
        direction="ltr",
    ),
    "id": LanguageProperties(
        font_path="fonts/Noto_Sans/NotoSans-VariableFont_wdth,wght.ttf",
        script="Latn",
        direction="ltr",
    ),
    "sw": LanguageProperties(
        font_path="fonts/Noto_Sans/NotoSans-VariableFont_wdth,wght.ttf",
        script="Latn",
        direction="ltr",
    ),
    # Cyrillic-script languages sharing the Noto Sans font
    "uk": LanguageProperties(
        font_path="fonts/Noto_Sans/NotoSans-VariableFont_wdth,wght.ttf",
        script="Cyrl",
        direction="ltr",
    ),
    "sr": LanguageProperties(
        font_path="fonts/Noto_Sans/NotoSans-VariableFont_wdth,wght.ttf",
        script="Cyrl",
        direction="ltr",
    ),
    "kk": LanguageProperties(
        font_path="fonts/Noto_Sans/NotoSans-VariableFont_wdth,wght.ttf",
        script="Cyrl",
        direction="ltr",
    ),
}


class BitmapTextRendererCore:
    """
    Shared internal logic for bitmap text renderers, including font setup,
    glyph shaping, and low-level rendering routines.
    """

    def __init__(
        self,
        lang_code: Language = "en",
        max_grid_height: int = 36,
        max_grid_width: int = 8192,
        max_char_height: int = 16,
    ):
        self.max_grid_height = max_grid_height
        self.max_grid_width = max_grid_width

        self.glyph_cache: dict[int, tuple[np.ndarray | None, int, int] | None] = {}

        self.lang_code = lang_code
        lang_properties = LANG_TO_PROPERTIES[lang_code]
        self.font_path = lang_properties.font_path
        self.script = lang_properties.script
        self.direction = lang_properties.direction
        self.language_c = lang_properties.language

        self.begin_of_sequence_marker = np.array(
            [
                [0, 0, 0, 0, 0, 0, 0, 0, 255, 0],
                [0, 0, 0, 0, 0, 0, 0, 255, 255, 0],
                [0, 0, 0, 0, 0, 0, 255, 255, 255, 0],
                [0, 0, 0, 0, 0, 255, 255, 255, 255, 0],
                [0, 0, 0, 0, 255, 255, 255, 255, 255, 0],
                [0, 0, 0, 255, 255, 255, 255, 255, 255, 0],
                [0, 0, 255, 255, 255, 255, 255, 255, 255, 0],
                [0, 255, 255, 255, 255, 255, 255, 255, 255, 0],
                [0, 255, 255, 255, 255, 255, 255, 255, 255, 0],
                [0, 0, 255, 255, 255, 255, 255, 255, 255, 0],
                [0, 0, 0, 255, 255, 255, 255, 255, 255, 0],
                [0, 0, 0, 0, 255, 255, 255, 255, 255, 0],
                [0, 0, 0, 0, 0, 255, 255, 255, 255, 0],
                [0, 0, 0, 0, 0, 0, 255, 255, 255, 0],
                [0, 0, 0, 0, 0, 0, 0, 255, 255, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 255, 0],
            ],
            dtype=np.uint8,
        )

        self.end_of_sequence_marker = np.fliplr(self.begin_of_sequence_marker)

        self.ESCAPE_MAPPING = {
            ord("\n"): r"\n",
            ord("\t"): r"\t",
            ord("\r"): r"\r",
        }

        if self.direction == "rtl":
            self.LTR_PATTERNS = regex.compile(
                r"(?:https?://[^\s]+|"  # URLs
                r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b|"  # e-mail
                r"\\[nrt]|"  # escaped control chars
                r"[\p{Latin}]+(?:[-._ ][\p{Latin}]+)*|"  # Latin words
                r"[\p{Nd}]+(?:[-./:, ][\p{Nd}]+)*)"  # numbers
            )

        self.face = freetype.Face(self.font_path)
        self.face.set_pixel_sizes(width=0, height=max_char_height)

        self.font_asc = self.face.size.ascender >> 6
        self.font_desc = abs(self.face.size.descender >> 6)
        self.line_height_inc = self.face.size.height >> 6

        self.space_gids = {
            self.face.get_char_index(chr(0x3000)),  # ideographic
            self.face.get_char_index(chr(0x0020)),  # regular whitespace
            self.face.get_char_index(chr(0x00A0)),  # no-break
            self.face.get_char_index(chr(0x2002)),  # en
            self.face.get_char_index(chr(0x2003)),  # em
        }
        if self.lang_code == "ko":
            # another whitespace glyph id, specific to Noto Sans KR
            self.space_gids.add(22496)

        space_advance_idx = self.face.get_char_index(" ")
        self.face.load_glyph(space_advance_idx)
        self.space_width = self.face.glyph.advance.x >> 6

        # fmt: off
        CJK_PUNCTUATION = [
            0x3001, 0x3002, 0x3004, 0x3008, 0x3009, 0x300A, 0x300B,
            0x300C, 0x300D, 0x300E, 0x300F, 0x3010, 0x3011, 0x3014,
            0x3015, 0x3016, 0x3017, 0x3018, 0x3019, 0x301A, 0x301B,
            0x301C, 0x301D, 0x301E, 0x301F, 0x3030, 0xFE30, 0xFE31,
            0xFE32, 0xFE33, 0xFE34, 0xFE35, 0xFE36, 0xFE37, 0xFE38,
            0xFE39, 0xFE3A, 0xFE3B, 0xFE3C, 0xFE3D, 0xFE3E, 0xFE3F,
            0xFE40, 0xFE41, 0xFE42, 0xFE43, 0xFE44, 0xFF01, 0xFF02,
            0xFF03, 0xFF04, 0xFF05, 0xFF06, 0xFF07, 0xFF08, 0xFF09,
            0xFF0A, 0xFF0B, 0xFF0C, 0xFF0D, 0xFF0E, 0xFF0F,
        ]  # fmt: on
        self.cjk_punct_gids = set()
        if self.lang_code in ["zh", "ja"]:
            for ucp in CJK_PUNCTUATION:
                gid = self.face.get_char_index(chr(ucp))
                if gid != 0:
                    self.cjk_punct_gids.add(gid)

        with open(self.font_path, "rb") as f:
            font_data = f.read()

        self.hb_font = hb.Font(hb.Face(font_data))
        self.hb_font.scale = (max_char_height << 6, max_char_height << 6)
        self.hb_font.ppem = (max_char_height, max_char_height)

    @property
    def bos_token(self) -> np.ndarray:
        return (
            self.begin_of_sequence_marker
            if self.direction == "ltr"
            else self.end_of_sequence_marker
        )

    @property
    def eos_token(self) -> np.ndarray:
        return (
            self.end_of_sequence_marker
            if self.direction == "ltr"
            else self.begin_of_sequence_marker
        )

    def codepoint_to_byte(self, text: str) -> list[int]:
        cp_to_byte = [0]
        byte_pos = 0

        for ch in text:
            code_point = ord(ch)

            if code_point < 0x80:
                byte_len = 1
            elif code_point < 0x800:
                byte_len = 2
            elif code_point < 0x10000:
                byte_len = 3
            else:
                byte_len = 4

            byte_pos += byte_len
            cp_to_byte.append(byte_pos)

        return cp_to_byte

    def segment_rtl_text(self, text: str) -> list[tuple[str, str, str, int]]:
        """
        Split an Arabic-script string into RTL and embedded LTR runs.

        Args:
            text (str): Full text segment.

        Returns:
            list[tuple[str, str, str, int]]: [(segment, direction, script, cp_start)].
        """
        segments = []
        last = 0
        for m in self.LTR_PATTERNS.finditer(text):
            if m.start() > last:
                segments.append((text[last : m.start()], "rtl", "Arab", last))
            segments.append((m.group(0), "ltr", "Latn", m.start()))
            last = m.end()
        if last < len(text):
            segments.append((text[last:], "rtl", "Arab", last))

        return segments

    def _shape_ltr_text(
        self, text: str, cp_to_byte: list[int]
    ) -> tuple[list[hb.GlyphInfo], list[hb.GlyphPosition], list[int]]:
        """
        Shape LTR text with HarfBuzz.

        Args:
            text: Input Unicode string to shape.
            cp_to_byte: Mapping from codepoint positions to byte positions.

        Returns:
            tuple: (glyph_infos, glyph_positions, glyph_clusters)

        For LTR text, logical order equals visual order, so no reversal is needed.
        """
        buffer = hb.Buffer()
        buffer.language = self.language_c
        buffer.script = self.script
        buffer.direction = self.direction

        buffer.add_str(text)
        hb.shape(self.hb_font, buffer)

        glyph_infos = list(buffer.glyph_infos)
        glyph_positions = list(buffer.glyph_positions)
        glyph_clusters = [cp_to_byte[info.cluster] for info in glyph_infos]

        return glyph_infos, glyph_positions, glyph_clusters

    def _shape_rtl_text(
        self, text: str, cp_to_byte: list[int]
    ) -> tuple[list[hb.GlyphInfo], list[hb.GlyphPosition], list[int]]:
        """
        Shape RTL text with HarfBuzz.

        Args:
            text: Input Unicode string to shape.
            cp_to_byte: Mapping from codepoint positions to byte positions.

        Returns:
            tuple: (glyph_infos, glyph_positions, glyph_clusters)

        Explanation on sequence reversal for RTL code below:
        RTL text requires segmentation and reversal to achieve correct visual order:
        - HarfBuzz shapes all runs in logical (left-to-right) index order
        - RTL segments must be reversed after shaping for correct visual placement
        - LTR segments within RTL context must also be reversed to prevent inversion
        (e.g., "14" would render as "41" without reversal)
        """
        glyph_infos, glyph_positions, glyph_clusters = [], [], []
        text_segments = self.segment_rtl_text(text)

        for text_seg, direction, script, cp_start in text_segments:
            buffer = hb.Buffer()
            buffer.language = self.language_c
            buffer.direction = direction
            buffer.script = script

            buffer.add_str(text_seg)
            hb.shape(self.hb_font, buffer)

            seg_infos = list(buffer.glyph_infos)
            seg_positions = list(buffer.glyph_positions)
            seg_clusters = [cp_to_byte[cp_start + si.cluster] for si in seg_infos]

            glyph_infos.extend(seg_infos[::-1])
            glyph_positions.extend(seg_positions[::-1])
            glyph_clusters.extend(seg_clusters[::-1])

        return glyph_infos, glyph_positions, glyph_clusters

    def get_harfbuzz_layout(
        self, text: str
    ) -> tuple[list[hb.GlyphInfo], list[hb.GlyphPosition], list[int]]:
        """
        Shape text with HarfBuzz and return glyph info, positions, and byte clusters.

        Args:
            text (str): Input Unicode string.

        Returns:
            tuple[list[hb.GlyphInfo], list[hb.GlyphPosition], list[int]]:
                Parallel lists of shaped glyphs, their positions, and the byte
                index in the original text each glyph maps to (via cluster mapping).
        """
        cp_to_byte = self.codepoint_to_byte(text)

        if self.direction == "ltr":
            return self._shape_ltr_text(text, cp_to_byte)
        else:
            return self._shape_rtl_text(text, cp_to_byte)

    def retrieve_or_update_cache(self, gid: int) -> tuple[np.ndarray, int, int] | None:
        cached = self.glyph_cache.get(gid)

        if cached is not None:  # previously seen glyph
            bmp_arr, bmp_left, bmp_top = cached

            return (bmp_arr, bmp_left, bmp_top) if bmp_arr is not None else None
        else:  # previously unseen glyph, add to cache
            self.face.load_glyph(gid, freetype.FT_LOAD_RENDER)
            bmp = self.face.glyph.bitmap

            if bmp.rows <= 0 or bmp.width <= 0 or not bmp._FT_Bitmap.buffer:
                self.glyph_cache[gid] = (None, 0, 0)
                return

            # get array representation fast
            # based on: https://github.com/rougier/freetype-py/issues/45#issuecomment-278126525
            pitch = abs(bmp.pitch)
            num_bytes = bmp.rows * pitch
            buffer = ctypes.cast(
                bmp._FT_Bitmap.buffer, ctypes.POINTER(ctypes.c_ubyte * num_bytes)
            )
            bmp_arr = np.frombuffer(buffer.contents, dtype=np.uint8).copy()

            if pitch == bmp.width:
                bmp_arr = bmp_arr.reshape(bmp.rows, bmp.width)
            else:
                # if there's padding, remove it
                bmp_arr = bmp_arr.reshape(bmp.rows, pitch)
                bmp_arr = bmp_arr[:, : bmp.width]

            bmp_left = self.face.glyph.bitmap_left
            bmp_top = self.face.glyph.bitmap_top
            self.glyph_cache[gid] = (bmp_arr, bmp_left, bmp_top)

            return bmp_arr, bmp_left, bmp_top

    def render_glyph_on_grid(
        self,
        grid: np.ndarray,
        gid: int,
        glyph_pos_hb: hb.GlyphPosition,
        cur_x: int,
        cur_y: int,
    ) -> None:
        """
        Place a pre-loaded FreeType glyph onto the destination grid, clipping to bounds.

        Args:
            grid (np.ndarray): Target bitmap.
            gid (int): Glyph ID.
            glyph_pos_hb (GlyphPosition): HarfBuzz offsets and advances.
            cur_x (int): Pen X position before offsets.
            cur_y (int): Baseline Y position.
        """
        cached = self.retrieve_or_update_cache(gid)
        if cached is None:
            return

        bmp_arr, bmp_left, bmp_top = cached
        bmp_rows, bmp_width = bmp_arr.shape

        hb_x_offset = glyph_pos_hb.x_offset >> 6
        hb_y_offset = glyph_pos_hb.y_offset >> 6

        # start with full space of new glyph, will be refined below
        src_x_start, src_x_end = 0, bmp_width
        src_y_start, src_y_end = 0, bmp_rows
        dst_x_start = cur_x + hb_x_offset + bmp_left
        dst_y_start = cur_y - bmp_top + hb_y_offset

        # if glyph starts above the grid
        if dst_y_start < 0:
            src_y_start += -dst_y_start
            dst_y_start = 0

        # if glyph extends below bottom
        if dst_y_start + (src_y_end - src_y_start) > self.max_grid_height:
            src_y_end = src_y_start + (self.max_grid_height - dst_y_start)

        # if glyph starts to the left of the grid
        if dst_x_start < 0:
            src_x_start += -dst_x_start
            dst_x_start = 0

        # if glyph extends beyond right edge of grid
        if dst_x_start + (src_x_end - src_x_start) > self.max_grid_width:
            src_x_end = src_x_start + (self.max_grid_width - dst_x_start)

        # place glyph in grid
        height = src_y_end - src_y_start
        width = src_x_end - src_x_start
        if height > 0 and width > 0:
            final_dst_y_end = dst_y_start + height
            final_dst_x_end = dst_x_start + width
            grid[dst_y_start:final_dst_y_end, dst_x_start:final_dst_x_end] = bmp_arr[
                src_y_start:src_y_end, src_x_start:src_x_end
            ]

    def _chunk_cj_text(
        self,
        g_infos: list[hb.GlyphInfo],
        g_positions: list[hb.GlyphPosition],
        g_clusters: list[int],
        text_bytes: bytes,
    ) -> list[WordChunk]:
        """
        Chunk CJ text where every glyph is a "word", but keep punctuation attached.

        Args:
            g_infos: List of HarfBuzz glyph info objects from text shaping.
            g_positions: List of HarfBuzz glyph position objects from text shaping.
            g_clusters: List mapping each glyph to its byte position in the original text.
            text_bytes: UTF-8 encoded bytes of the original text.

        Returns:
            list[WordChunk]: List of word chunks with glyph data and whitespace flags.
        """
        chunks = []
        i = 0

        while i < len(g_infos):
            start_cluster = g_clusters[i]
            g_info, g_pos = g_infos[i], g_positions[i]

            cur_chunk_glyphs = [(g_info, g_pos)]
            cur_chunk_width = g_pos.x_advance >> 6

            j = i + 1
            while j < len(g_infos) and g_infos[j].codepoint in self.cjk_punct_gids:
                cur_chunk_glyphs.append((g_infos[j], g_positions[j]))
                cur_chunk_width += g_positions[j].x_advance >> 6
                j += 1

            end_cluster = g_clusters[j] if j < len(g_clusters) else len(text_bytes)
            word_text = text_bytes[start_cluster:end_cluster].decode("utf-8")

            chunks.append(
                WordChunk(
                    text=word_text,
                    glyphs=cur_chunk_glyphs,
                    width=cur_chunk_width,
                    has_trailing_whitespace=False,
                )
            )

            i = j

        return chunks

    def _chunk_non_cj_text(
        self,
        g_infos: list[hb.GlyphInfo],
        g_positions: list[hb.GlyphPosition],
        g_clusters: list[int],
        text_bytes: bytes,
    ) -> list[WordChunk]:
        """
        Chunk non-CJ (i.e., whitespace-delimited) text into word chunks.

        Args:
            g_infos: List of HarfBuzz glyph info objects from text shaping.
            g_positions: List of HarfBuzz glyph position objects from text shaping.
            g_clusters: List mapping each glyph to its byte position in the original text.
            text_bytes: UTF-8 encoded bytes of the original text.

        Returns:
            list[WordChunk]: List of word chunks with glyph data and whitespace flags.
        """
        chunks = []
        cur_chunk_glyphs = []
        cur_chunk_width = 0
        start_cluster = None

        for i, (g_info, g_pos) in enumerate(zip(g_infos, g_positions)):
            is_space = g_info.codepoint in self.space_gids

            if not is_space:
                if start_cluster is None:
                    start_cluster = g_clusters[i]

                cur_chunk_glyphs.append((g_info, g_pos))
                cur_chunk_width += g_pos.x_advance >> 6

            elif is_space and cur_chunk_glyphs:
                end_cluster = (
                    g_clusters[i + 1] if i + 1 < len(g_clusters) else len(text_bytes)
                )
                word_text = text_bytes[start_cluster:end_cluster].decode("utf-8")

                chunks.append(
                    WordChunk(
                        text=word_text,
                        glyphs=cur_chunk_glyphs,
                        width=cur_chunk_width,
                        has_trailing_whitespace=True,
                    )
                )
                cur_chunk_glyphs = []
                cur_chunk_width = 0
                start_cluster = None

        # final word; does not have trailing whitespace
        if cur_chunk_glyphs:
            word_text = text_bytes[start_cluster : len(text_bytes)].decode("utf-8")

            chunks.append(
                WordChunk(
                    text=word_text,
                    glyphs=cur_chunk_glyphs,
                    width=cur_chunk_width,
                    has_trailing_whitespace=False,
                )
            )

        return chunks

    def get_word_chunks(self, text: str) -> list[WordChunk]:
        """
        Split text into word chunks, returning each word's true glyph width
        and a flag indicating if it was followed by a space.

        Args:
            text (str): The text to chunk.

        Returns:
            list[WordChunk]: A list of word chunks.
        """
        if not text:
            return []

        text = text.translate(self.ESCAPE_MAPPING)
        text_bytes = text.encode("utf-8")

        g_infos, g_positions, g_clusters = self.get_harfbuzz_layout(text)
        if not g_infos:
            return []

        if self.lang_code in ["zh", "ja"]:
            return self._chunk_cj_text(g_infos, g_positions, g_clusters, text_bytes)
        else:
            return self._chunk_non_cj_text(g_infos, g_positions, g_clusters, text_bytes)


class StatefulBitmapTextRenderer(BitmapTextRendererCore):
    """
    A stateful text renderer for incrementally composing text into bitmap grids.

    Maintains rendering position across multiple samples to support
    a continuous rendering process without whitespace (padding).
    """

    def __init__(
        self,
        lang_code: Language,
        max_grid_height: int,
        max_grid_width: int,
        max_char_height: int = 16,
        flip_rtl: bool = False,
    ):
        """
        Initialize the stateful renderer.

        Args:
            lang_code (Language): Language code (e.g., "en", "zh", "ja").
            max_grid_height (int): Maximum height of the rendered image grid.
            max_grid_width (int): Maximum width of the rendered image grid.
            max_char_height (int): Maximum pixel height of a single character.
            flip_rtl (bool): Whether to flip RTL text for left-to-right layout.
        """
        super().__init__(
            lang_code=lang_code,
            max_grid_height=max_grid_height,
            max_grid_width=max_grid_width,
            max_char_height=max_char_height,
        )

        self.flip_rtl = flip_rtl

        self.image_grid: np.ndarray | None = None
        self.completed_pages: list[tuple[np.ndarray, str]] = []
        self.is_grid_incomplete: bool = False

        self.cur_x: int = 0
        self.cur_y: int = 0

        self._reset_cursor()

    def _reset_cursor(self):
        """Initialize the cursor depending on direction."""
        self.cur_y = self.font_asc
        self.cur_x = 0 if self.direction == "ltr" else self.max_grid_width

    def start_new_page(self):
        """Start a new blank page (grid) and reset the cursor position."""
        self.image_grid = np.zeros(
            (self.max_grid_height, self.max_grid_width), dtype=np.uint8
        )
        self.cur_page_text_parts = []
        self.is_grid_incomplete = False
        self._reset_cursor()

    def _maybe_wrap_line(self, block_width: int):
        """
        Perform line-wrapping check.

        Args:
            block_width (int): Width of the block that needs to be placed.
        """
        is_ltr = self.direction == "ltr"

        # cur_x > 0 (LTR) and cur_x < max_width (RTL) ensure we don't wrap if it's start of line
        needs_wrap = (
            is_ltr and self.cur_x > 0 and self.cur_x + block_width > self.max_grid_width
        ) or (
            not is_ltr
            and self.cur_x < self.max_grid_width
            and self.cur_x - block_width < 0
        )

        if needs_wrap:
            self.cur_y += self.line_height_inc
            self.cur_x = 0 if is_ltr else self.max_grid_width

    def render_atomic_chunk(
        self,
        chunk: Union[np.ndarray, list[tuple[hb.GlyphInfo, hb.GlyphPosition]]],
        width: int,
        text_repr: str,
    ):
        """
        Render a pre-defined atomic chunk (a word's glyphs or a marker token)
        onto the internally managed grid, handling all layout logic.

        Args:
            chunk: A numpy array (for BOS/EOS) or a list of glyph tuples (for text).
            width: The pixel width of the chunk.
        """
        if self.image_grid is None:
            self.start_new_page()
        assert self.image_grid is not None

        is_ltr = self.direction == "ltr"
        self._maybe_wrap_line(width)

        # check vertical overflow and start new page if needed
        if self.cur_y + self.font_desc > self.max_grid_height:
            if self.is_grid_incomplete:
                page_text = "".join(self.cur_page_text_parts).strip()
                self.completed_pages.append((self.image_grid, page_text))
            self.start_new_page()

        # render the chunk
        self.cur_page_text_parts.append(text_repr)
        self.is_grid_incomplete = True
        if isinstance(chunk, np.ndarray):  # BOS/EOS token
            h, w = chunk.shape
            # BOS/EOS have fixed height position across all languages
            if is_ltr:
                self.image_grid[4 : 4 + h, self.cur_x : self.cur_x + w] = chunk
                self.cur_x += chunk.shape[1]
            else:
                self.cur_x -= w
                self.image_grid[4 : 4 + h, self.cur_x : self.cur_x + w] = chunk

        else:  # list of glyphs (word)
            for g_info, g_pos in chunk:
                gid = g_info.codepoint

                # for RTL, move cursor before placing glyph
                if not is_ltr:
                    self.cur_x -= g_pos.x_advance >> 6

                self.render_glyph_on_grid(
                    self.image_grid, gid, g_pos, self.cur_x, self.cur_y
                )

                if is_ltr:
                    self.cur_x += g_pos.x_advance >> 6

    def _get_completed_pages(self) -> Iterator[tuple[np.ndarray, str]]:
        """
        Yield completed pages with appropriate post-processing,
        and their corresponding text.
        """
        should_flip = self.direction == "rtl" and self.flip_rtl

        for page, text in self.completed_pages:
            yield (page if not should_flip else np.fliplr(page)), text

        self.completed_pages = []

    def _get_final_page(self) -> Iterator[tuple[np.ndarray, str]]:
        """Yield the final incomplete page if it has content."""
        if self.image_grid is not None and self.is_grid_incomplete:
            should_flip = self.direction == "rtl" and self.flip_rtl
            page = self.image_grid
            page_text = "".join(self.cur_page_text_parts).strip()

            yield (page if not should_flip else np.fliplr(page)), page_text


class GreedyPacker:
    """
    Orchestrate the packing of text samples into fully utilized image grids
    by using a stateful BitmapTextRenderer.

    This packer is responsible for dataset-level logic, such as handling sample
    boundaries with BOS/EOS tokens and ensuring they are not orphaned. It delegates
    all actual rendering and layout tasks to the renderer instance.
    """

    def __init__(self, renderer: StatefulBitmapTextRenderer):
        """
        Initialize the packer with a specific text renderer.

        Args:
            renderer: An instantiated BitMapTextRenderer for a specific language.
        """
        self.renderer = renderer
        self.space_width = self.renderer.space_width

    def pack_generator(
        self, text_samples: Iterable[str], add_bos: bool = True, add_eos: bool = True
    ) -> Iterator[tuple[np.ndarray, str]]:
        """
        Pack text samples into continuously rendered image grids with BOS/EOS.

        Processes each sample by wrapping it with BOS/EOS tokens and rendering
        word by word. Yields completed grids as they are filled, ensuring
        BOS+first_word and last_word+EOS are never split across lines.

        Args:
            text_samples: Iterable of text strings to pack and render.

        Yields:
            np.ndarray: Completed image grids containing rendered text.
        """
        self.renderer.start_new_page()
        is_ltr = self.renderer.direction == "ltr"

        for sample_text in text_samples:
            if not sample_text:
                continue

            word_chunks = self.renderer.get_word_chunks(sample_text)
            if not word_chunks:
                continue

            bos_width = self.renderer.bos_token.shape[1] if add_bos else 0
            eos_width = self.renderer.eos_token.shape[1] if add_eos else 0
            first_word = word_chunks[0]

            if len(word_chunks) == 1:
                # single word: keep BOS + word + EOS together on the same line
                self.renderer._maybe_wrap_line(bos_width + first_word.width + eos_width)
                if add_bos:
                    self.renderer.render_atomic_chunk(
                        self.renderer.bos_token, bos_width, "<s>"
                    )
                self.renderer.render_atomic_chunk(
                    first_word.glyphs, first_word.width, first_word.text
                )
                if add_eos:
                    self.renderer.render_atomic_chunk(
                        self.renderer.eos_token, eos_width, "</s>"
                    )
                yield from self.renderer._get_completed_pages()
                continue

            # BOS + first word always go together
            fw_total_width = first_word.width + (
                self.space_width if first_word.has_trailing_whitespace else 0
            )
            self.renderer._maybe_wrap_line(bos_width + fw_total_width)

            if add_bos:
                self.renderer.render_atomic_chunk(
                    self.renderer.bos_token, bos_width, "<s>"
                )
            self.renderer.render_atomic_chunk(
                first_word.glyphs, first_word.width, first_word.text
            )
            if first_word.has_trailing_whitespace:
                self.renderer.cur_x += self.space_width if is_ltr else -self.space_width
            yield from self.renderer._get_completed_pages()

            # render middle words
            for word in word_chunks[1:-1]:
                self.renderer.render_atomic_chunk(word.glyphs, word.width, word.text)
                if word.has_trailing_whitespace:
                    self.renderer.cur_x += (
                        self.space_width if is_ltr else -self.space_width
                    )
                yield from self.renderer._get_completed_pages()

            # last word + EOS always go together
            last_word = word_chunks[-1]
            self.renderer._maybe_wrap_line(last_word.width + eos_width)
            self.renderer.render_atomic_chunk(
                last_word.glyphs, last_word.width, last_word.text
            )
            if add_eos:
                self.renderer.render_atomic_chunk(
                    self.renderer.eos_token, eos_width, "</s>"
                )
            yield from self.renderer._get_completed_pages()

        yield from self.renderer._get_final_page()


class SingleSampleBitmapTextRenderer(BitmapTextRendererCore):
    """
    Render one sample onto one grid.

    If the sample does not fit, rendering stops at the first atomic chunk that
    would overflow vertically. The already-rendered prefix is returned.
    """

    def __init__(
        self,
        lang_code: Language,
        max_grid_height: int,
        max_grid_width: int,
        max_char_height: int = 16,
        flip_rtl: bool = False,
    ):
        """
        Initialize the stateful renderer.

        Args:
            lang_code (Language): Language code (e.g., "en", "zh", "ja").
            max_grid_height (int): Maximum height of the rendered image grid.
            max_grid_width (int): Maximum width of the rendered image grid.
            max_char_height (int): Maximum pixel height of a single character.
            flip_rtl (bool): Whether to flip RTL text for left-to-right layout.
        """
        super().__init__(
            lang_code=lang_code,
            max_grid_height=max_grid_height,
            max_grid_width=max_grid_width,
            max_char_height=max_char_height,
        )

        self.flip_rtl = flip_rtl

        self.image_grid: np.ndarray | None = None
        self.cur_page_text_parts: list[str] = []
        self.sample_full: bool = False

        self.cur_x: int = 0
        self.cur_y: int = 0

        self._reset_cursor()

    def render_sample(
        self, sample_text: str, add_bos: bool = True, add_eos: bool = True
    ) -> tuple[np.ndarray, str] | None:
        """
        Render one sample onto one fresh page.

        Returns None if the sample is empty or cannot produce any word chunks.
        """
        if not sample_text:
            return None

        word_chunks = self.get_word_chunks(sample_text)
        if not word_chunks:
            return None

        self.start_new_page()

        is_ltr = self.direction == "ltr"

        if add_bos:
            bos_width = self.bos_token.shape[1]
            self.render_atomic_chunk(self.bos_token, bos_width, "<s>")

        for word in word_chunks:
            ok = self.render_atomic_chunk(word.glyphs, word.width, word.text)
            if not ok:
                return self.finalize_sample()

            if word.has_trailing_whitespace:
                self.cur_x += self.space_width if is_ltr else -self.space_width

        if add_eos:
            eos_width = self.eos_token.shape[1]
            self.render_atomic_chunk(self.eos_token, eos_width, "</s>")

        return self.finalize_sample()

    def _reset_cursor(self):
        """Initialize the cursor depending on direction."""
        self.cur_y = self.font_asc
        self.cur_x = 0 if self.direction == "ltr" else self.max_grid_width

    def start_new_page(self):
        """Start a new blank page (grid) and reset the cursor position."""
        self.image_grid = np.zeros(
            (self.max_grid_height, self.max_grid_width), dtype=np.uint8
        )
        self.cur_page_text_parts = []
        self.sample_full = False
        self._reset_cursor()

    def _maybe_wrap_line(self, block_width: int):
        """
        Perform line-wrapping check.

        Args:
            block_width (int): Width of the block that needs to be placed.
        """
        is_ltr = self.direction == "ltr"

        # cur_x > 0 (LTR) and cur_x < max_width (RTL) ensure we don't wrap if it's start of line
        needs_wrap = (
            is_ltr and self.cur_x > 0 and self.cur_x + block_width > self.max_grid_width
        ) or (
            not is_ltr
            and self.cur_x < self.max_grid_width
            and self.cur_x - block_width < 0
        )

        if needs_wrap:
            self.cur_y += self.line_height_inc
            self.cur_x = 0 if is_ltr else self.max_grid_width

    def render_atomic_chunk(
        self,
        chunk: Union[np.ndarray, list[tuple[hb.GlyphInfo, hb.GlyphPosition]]],
        width: int,
        text_repr: str,
    ):
        """
        Try to render one atomic chunk onto the current sample page.

        Returns:
            True if the chunk was rendered.
            False if the chunk would overflow the page vertically.
        """
        if self.image_grid is None:
            self.start_new_page()
        assert self.image_grid is not None

        if self.sample_full:
            return False

        is_ltr = self.direction == "ltr"
        self._maybe_wrap_line(width)

        if self.cur_y + self.font_desc > self.max_grid_height:
            self.sample_full = True
            return False

        self.cur_page_text_parts.append(text_repr)

        # render the chunk
        if isinstance(chunk, np.ndarray):  # BOS/EOS token
            h, w = chunk.shape
            # BOS/EOS have fixed height position across all languages
            if is_ltr:
                self.image_grid[4 : 4 + h, self.cur_x : self.cur_x + w] = chunk
                self.cur_x += w
            else:
                self.cur_x -= w
                self.image_grid[4 : 4 + h, self.cur_x : self.cur_x + w] = chunk

        else:  # list of glyphs (word)
            for g_info, g_pos in chunk:
                gid = g_info.codepoint

                # for RTL, move cursor before placing glyph
                if not is_ltr:
                    self.cur_x -= g_pos.x_advance >> 6

                self.render_glyph_on_grid(
                    self.image_grid, gid, g_pos, self.cur_x, self.cur_y
                )

                if is_ltr:
                    self.cur_x += g_pos.x_advance >> 6

        return True

    def finalize_sample(self) -> tuple[np.ndarray, str]:
        assert self.image_grid is not None

        page = self.image_grid
        if self.direction == "rtl" and self.flip_rtl:
            page = np.fliplr(page)

        page_text = "".join(self.cur_page_text_parts).strip()

        return page, page_text

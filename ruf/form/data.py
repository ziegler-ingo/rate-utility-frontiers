import json
from pathlib import Path
from collections.abc import Callable

import numpy as np
import sentencepiece as spm
import torch
from torch.utils.data import Dataset

from ruf import constants as const
from ruf.rendering import SingleSampleBitmapTextRenderer, Language


def _modality_rate_name(modality: const.Modality) -> str:
    try:
        return const.MODALITY_TO_SOURCE_RATE_NAME[modality]
    except KeyError as exc:
        raise ValueError(f"Unsupported modality: {modality!r}") from exc


def max_source_rate_for_regime(regime: str, modality: const.Modality) -> int:
    """Return the fixed padded length for a whole regime/modality pair.

    For token/byte modalities the returned value is the target sequence length.
    For pixel modality the returned value is the target number of patches, so the
    padded image width is ``value * PATCH_W``.
    """
    rate_name = _modality_rate_name(modality)
    prefix = f"{regime}|"
    values = [
        value
        for key, value in const.MAX_SOURCE_RATES.items()
        if key.startswith(prefix) and key.endswith(f"|{rate_name}")
    ]
    if not values:
        raise KeyError(
            f"No max source rate configured for regime={regime!r}, "
            f"modality={rate_name!r}"
        )
    return max(values)


def load_sib200(
    sib_code: str,
    cache_dir: str | Path = const.SIB200_DIR,
    split: str | None = None,
) -> dict[str, str]:
    path = Path(cache_dir) / f"{sib_code}.{const.SIB200_ALL_SPLITS_FILENAME}"
    if not path.exists():
        raise FileNotFoundError(
            f"Expected cached SIB-200 file at {path}. "
            "This loader is cache-only and does not download or search elsewhere."
        )

    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise TypeError(f"Expected {path} to contain a JSON object, got {type(data)}")

    bad_values = [key for key, value in data.items() if not isinstance(value, str)]
    if bad_values:
        raise TypeError(
            f"Expected all values in {path} to be strings. "
            f"First bad key: {bad_values[0]!r}"
        )

    if split is not None:
        if split not in const.SIB200_SPLITS:
            raise ValueError(
                f"Unsupported split {split!r}. Expected one of {const.SIB200_SPLITS}."
            )

        prefix = f"{split}:"
        data = {key: value for key, value in data.items() if key.startswith(prefix)}

        if not data:
            raise ValueError(
                f"No examples for split={split!r} found in {path}. "
                f"Expected keys starting with {prefix!r}."
            )

    return data


# ── pixel rendering ───────────────────────────────────────────────────────────

_RENDERERS: dict = {}


def _get_renderer(lang_code: Language):
    if lang_code not in _RENDERERS:

        _RENDERERS[lang_code] = SingleSampleBitmapTextRenderer(
            lang_code=lang_code,
            max_grid_height=const.PATCH_H,
            max_grid_width=4096,
            flip_rtl=False,
        )
    return _RENDERERS[lang_code]


def _render(text: str, lang_code: Language) -> torch.Tensor:
    """Render text to FloatTensor(1, 36, W) in [0,1], W a multiple of PATCH_W."""
    renderer = _get_renderer(lang_code)
    result = renderer.render_sample(text, add_bos=False, add_eos=False)
    if result is None:
        raise ValueError("Empty rendered samples.")

    grid, _ = result  # (PATCH_H, 4096) uint8
    # crop to content bounding box, aligned to PATCH_W (handles RTL: content on right)
    cols = np.any(grid > 0, axis=0)
    if cols.any():
        nz = np.flatnonzero(cols)
        first_col = (
            int(nz[0]) // const.PATCH_W
        ) * const.PATCH_W  # align down to patch boundary
        last_col = int(nz[-1]) + 1
        grid_w = max(
            const.PATCH_W,
            ((last_col - first_col + const.PATCH_W - 1) // const.PATCH_W)
            * const.PATCH_W,
        )

        img = (
            torch.from_numpy(grid[:, first_col : first_col + grid_w])
            .float()
            .unsqueeze(0)
        )
        img = img / 255.0
        img = (img - const.MEAN) / const.STD

        return img
    else:
        raise ValueError("Rendering problem")


# ── dataset ───────────────────────────────────────────────────────────────────


class FormDataset(Dataset):
    """All sentences from all languages in a regime, pooled into one flat list.

    Each item is a single encoded sequence (LongTensor of token or byte ids)
    or a rendered image (FloatTensor of shape (1, 36, W)) for pixel modality.
    """

    def __init__(
        self,
        regime: str,
        modality: const.Modality,
        split: str | None = None,
        sib200_cache_dir: str | Path = const.SIB200_DIR,
    ):
        assert regime in const.REGIMES, f"{regime!r} not in REGIMES"

        self.regime = regime
        self.modality = modality
        self.max_source_rate = max_source_rate_for_regime(regime, modality)
        self.sib200_cache_dir = Path(sib200_cache_dir)
        self.split = split

        self.sp: spm.SentencePieceProcessor | None = None
        if modality == const.Modality.TOKEN:
            tok_name = next(iter(const.REGIMES[regime].values()))[0]
            self.sp = spm.SentencePieceProcessor()
            self.sp.load(str(const.TOKENIZERS_DIR / f"{tok_name}.model"))  # type: ignore

        self.sequences: list[torch.Tensor] = []
        for sib_code, (_, lang_code) in const.REGIMES[regime].items():
            split_data = load_sib200(
                sib_code, cache_dir=self.sib200_cache_dir, split=split
            )

            for text in split_data.values():
                match modality:
                    case const.Modality.TOKEN:
                        ids = self.sp.encode(text)  # type: ignore
                        if ids:
                            self.sequences.append(torch.tensor(ids, dtype=torch.long))
                    case const.Modality.BYTE:
                        ids = list(text.encode("utf-8"))
                        if ids:
                            self.sequences.append(torch.tensor(ids, dtype=torch.long))
                    case const.Modality.PIXEL:
                        img = _render(text, lang_code)  # type: ignore
                        if img.shape[2] > 0:
                            self.sequences.append(img)

        self._validate_lengths()

    def _validate_lengths(self) -> None:
        too_long: list[tuple[int, int]] = []
        for idx, sequence in enumerate(self.sequences):
            length = _sequence_source_length(sequence)
            if length > self.max_source_rate:
                too_long.append((idx, length))
                if len(too_long) >= 5:
                    break

        if too_long:
            examples = ", ".join(
                f"idx={idx}, length={length}" for idx, length in too_long
            )
            raise ValueError(
                f"Some {self.regime}/{_modality_rate_name(self.modality)} "
                f"sequences exceed configured max_source_rate={self.max_source_rate}: "
                f"{examples}"
            )

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.sequences[idx]

    def collate(self, batch: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Collate using this dataset's fixed regime/modality length."""
        return collate(batch, pad_to=self.max_source_rate)

    @property
    def vocab_size(self) -> int:
        """Discrete output size (not meaningful for pixel; use output_size)."""
        match self.modality:
            case const.Modality.TOKEN:
                assert self.sp is not None
                return self.sp.vocab_size()
            case const.Modality.BYTE:
                return 256
            case const.Modality.PIXEL:
                raise AttributeError(
                    "pixel modality has no vocab_size; use output_size"
                )

    @property
    def output_size(self) -> int:
        """Output dimensionality: vocab size for token/byte, patch size for pixel."""
        match self.modality:
            case const.Modality.TOKEN:
                assert self.sp is not None
                return self.sp.vocab_size()
            case const.Modality.BYTE:
                return 256
            case const.Modality.PIXEL:
                return const.PATCH_H * const.PATCH_W


# ── collation ─────────────────────────────────────────────────────────────────


def _sequence_source_length(sequence: torch.Tensor) -> int:
    if sequence.dim() == 1:  # token or byte: (T,)
        return len(sequence)
    return sequence.shape[2] // const.PATCH_W  # pixel: (1, 36, W), length in patches


def make_collate(regime: str, modality: const.Modality) -> Callable:
    """Return a fixed-length collate_fn for DataLoader."""
    return lambda batch: collate(
        batch, pad_to=max_source_rate_for_regime(regime, modality)
    )


def collate(
    batch: list[torch.Tensor], pad_to: int
) -> tuple[torch.Tensor, torch.Tensor]:
    B = len(batch)
    if batch[0].dim() == 1:  # token or byte: (T,)
        max_len = pad_to
        tokens = torch.zeros(B, max_len, dtype=torch.long)
        mask = torch.zeros(B, max_len, dtype=torch.long)
        for i, s in enumerate(batch):
            if len(s) > max_len:
                raise ValueError(
                    f"Sequence length {len(s)} exceeds padded length {max_len}."
                )
            tokens[i, : len(s)] = s
            mask[i, : len(s)] = 1
        return tokens, mask
    else:  # pixel: (1, 36, W)
        T = pad_to
        max_w = T * const.PATCH_W

        padded = torch.full(
            (B, 1, const.PATCH_H, max_w), (0.0 - const.MEAN) / const.STD
        )
        mask = torch.zeros(B, T, dtype=torch.long)
        for i, s in enumerate(batch):
            if s.shape[2] > max_w:
                raise ValueError(
                    f"Rendered width {s.shape[2]} exceeds padded width {max_w} "
                    f"({T} patches)."
                )
            padded[i, :, :, : s.shape[2]] = s
            mask[i, : s.shape[2] // const.PATCH_W] = 1
        return padded, mask

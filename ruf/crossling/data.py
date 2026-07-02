import json
from pathlib import Path
from collections.abc import Callable

import numpy as np
import sentencepiece as spm
import torch
from torch.utils.data import Dataset

from ruf import constants as const
from ruf.rendering import SingleSampleBitmapTextRenderer, Language


def _sib_key_sort_key(key: str) -> tuple[int, int]:
    split, idx = key.split(":", 1)
    return const.SPLIT_ORDER[split], int(idx)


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
        first_col = (int(nz[0]) // const.PATCH_W) * const.PATCH_W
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


class CrossLingualDataset(Dataset):
    """Parallel SIB-200 samples across all languages in a regime.

    __getitem__(i) returns a tuple with one tensor per regime language.
    The tuple order is fixed by REGIMES[regime].items().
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
        self.split = split
        self.sib200_cache_dir = Path(sib200_cache_dir)
        self.max_source_rate = max_source_rate_for_regime(regime, modality)

        self.languages = list(const.REGIMES[regime].items())
        # Each entry: (sib_code, (tok_name, lang_code))

        self.sp: spm.SentencePieceProcessor | None = None
        if modality == const.Modality.TOKEN:
            tok_name = self.languages[0][1][0]
            self.sp = spm.SentencePieceProcessor()
            self.sp.load(str(const.TOKENIZERS_DIR / f"{tok_name}.model"))  # type: ignore

        language_data = [
            load_sib200(sib_code, cache_dir=self.sib200_cache_dir, split=split)
            for sib_code, _ in self.languages
        ]

        key_set = set(language_data[0])
        for (sib_code, _), data in zip(self.languages[1:], language_data[1:]):
            if set(data) != key_set:
                missing = sorted(key_set - set(data), key=_sib_key_sort_key)[:5]
                extra = sorted(set(data) - key_set, key=_sib_key_sort_key)[:5]
                raise ValueError(
                    f"Parallel SIB-200 keys do not match for {sib_code!r}. "
                    f"Missing examples: {missing}. Extra examples: {extra}."
                )

        self.keys = sorted(key_set, key=_sib_key_sort_key)

        self.samples: list[tuple[torch.Tensor, ...]] = [
            tuple(
                self._make_sequence(
                    text=data[key],
                    lang_code=lang_code,  # type: ignore
                    key=key,
                )
                for data, (_, (_, lang_code)) in zip(language_data, self.languages)
            )
            for key in self.keys
        ]

        self._validate_lengths()

    def _make_sequence(self, text: str, lang_code: Language, key: str) -> torch.Tensor:
        match self.modality:
            case const.Modality.TOKEN:
                assert self.sp is not None
                ids = self.sp.encode(text)  # type: ignore
                if not ids:
                    raise ValueError(f"Empty token sequence for key={key!r}.")
                return torch.tensor(ids, dtype=torch.long)

            case const.Modality.BYTE:
                ids = list(text.encode("utf-8"))
                if not ids:
                    raise ValueError(f"Empty byte sequence for key={key!r}.")
                return torch.tensor(ids, dtype=torch.long)

            case const.Modality.PIXEL:
                return _render(text, lang_code)

            case _:
                raise ValueError(f"Unsupported modality: {self.modality!r}")

    def _validate_lengths(self) -> None:
        for sample_idx, sample in enumerate(self.samples):
            key = self.keys[sample_idx]

            for lang_idx, sequence in enumerate(sample):
                length = _sequence_source_length(sequence)

                if length > self.max_source_rate:
                    sib_code, (_, lang_code) = self.languages[lang_idx]
                    raise ValueError(
                        f"{self.regime}/{_modality_rate_name(self.modality)} "
                        f"sequence exceeds max_source_rate={self.max_source_rate}. "
                        f"key={key!r}, language_index={lang_idx}, "
                        f"sib_code={sib_code!r}, lang_code={lang_code!r}, "
                        f"length={length}."
                    )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
        return self.samples[idx]

    def collate(
        self,
        batch: list[tuple[torch.Tensor, ...]],
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        return collate(batch, pad_to=self.max_source_rate)

    @property
    def vocab_size(self) -> int:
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
        match self.modality:
            case const.Modality.TOKEN:
                assert self.sp is not None
                return self.sp.vocab_size()
            case const.Modality.BYTE:
                return 256
            case const.Modality.PIXEL:
                return const.PATCH_H * const.PATCH_W


def _sequence_source_length(sequence: torch.Tensor) -> int:
    if sequence.dim() == 1:  # token or byte: (T,)
        return len(sequence)
    return sequence.shape[2] // const.PATCH_W  # pixel: (1, 36, W), length in patches


def make_collate(regime: str, modality: const.Modality) -> Callable:
    return lambda batch: collate(
        batch, pad_to=max_source_rate_for_regime(regime, modality)
    )


def collate(
    batch: list[tuple[torch.Tensor, ...]], pad_to: int
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    n_langs = len(batch[0])

    if any(len(sample) != n_langs for sample in batch):
        raise ValueError("Inconsistent number of languages in semantic batch.")

    xs: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []

    for language_batch in zip(*batch):
        x_lang, mask_lang = _collate_one_language(
            list(language_batch),
            pad_to=pad_to,
        )
        xs.append(x_lang)
        masks.append(mask_lang)

    return tuple(xs), tuple(masks)


def _collate_one_language(
    batch: list[torch.Tensor], pad_to: int
) -> tuple[torch.Tensor, torch.Tensor]:
    B = len(batch)

    if batch[0].dim() == 1:  # token or byte: (T,)
        x = torch.zeros(B, pad_to, dtype=torch.long)
        mask = torch.zeros(B, pad_to, dtype=torch.long)

        for i, sequence in enumerate(batch):
            T = len(sequence)
            if T > pad_to:
                raise ValueError(f"Sequence length {T} exceeds padded length {pad_to}.")

            x[i, :T] = sequence
            mask[i, :T] = 1

        return x, mask

    # pixel: (1, PATCH_H, W)
    T = pad_to
    max_w = T * const.PATCH_W

    x = torch.full((B, 1, const.PATCH_H, max_w), (0.0 - const.MEAN) / const.STD)
    mask = torch.zeros(B, T, dtype=torch.long)

    for i, image in enumerate(batch):
        W = image.shape[2]
        if W > max_w:
            raise ValueError(
                f"Rendered width {W} exceeds padded width {max_w} " f"({T} patches)."
            )

        x[i, :, :, :W] = image
        mask[i, : W // const.PATCH_W] = 1

    return x, mask

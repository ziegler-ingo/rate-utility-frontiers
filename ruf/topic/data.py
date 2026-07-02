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
    """Sort cached SIB-200 keys like train:0, validation:0, test:0."""
    split, idx = key.split(":", 1)
    if split not in const.SPLIT_ORDER:
        raise ValueError(
            f"Unsupported SIB-200 key split {split!r} in key={key!r}. "
            f"Expected one of {const.SIB200_SPLITS}."
        )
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
    sib_code: str, cache_dir: str | Path = const.SIB200_DIR, split: str | None = None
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


def load_index_to_label(cache_dir: str | Path = const.SIB200_DIR) -> dict[str, int]:
    """Load global mapping from SIB-200 example index to integer class label.

    Expected layout:
        cache_dir / "index_to_label.json"

    Expected format:
        {"train:431": 1, ...}
    """
    path = Path(cache_dir) / const.INDEX_TO_LABEL_FILENAME

    if not path.exists():
        raise FileNotFoundError(f"Expected index-to-label file at {path}")

    data = json.loads(path.read_text())

    if not isinstance(data, dict):
        raise TypeError(f"Expected {path} to contain a JSON object")

    return {str(key): int(value) for key, value in data.items()}


def load_label_mapping(cache_dir: str | Path = const.SIB200_DIR) -> dict[str, int]:
    """Load class-name to class-id mapping."""
    cache_dir = Path(cache_dir)
    path = cache_dir / const.LABEL_MAPPING_FILENAME

    if not path.exists():
        raise FileNotFoundError(f"Expected label mapping file at {path}.")

    data = json.loads(path.read_text())

    if not isinstance(data, dict):
        raise TypeError(f"Expected {path} to contain a JSON object")

    return {str(key): int(value) for key, value in data.items()}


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
    """Render text to centered FloatTensor(1, PATCH_H, W), W multiple of PATCH_W."""
    renderer = _get_renderer(lang_code)
    result = renderer.render_sample(text, add_bos=False, add_eos=False)

    if result is None:
        raise ValueError("Empty rendered sample.")

    grid, _ = result  # (PATCH_H, 4096) uint8

    # Crop to content bounding box, aligned to PATCH_W. This also handles RTL
    # scripts where content may be rendered on the right side of the canvas.
    cols = np.any(grid > 0, axis=0)
    if not cols.any():
        raise ValueError("Rendering problem: no non-empty columns")

    nz = np.flatnonzero(cols)
    first_col = (int(nz[0]) // const.PATCH_W) * const.PATCH_W
    last_col = int(nz[-1]) + 1

    grid_w = max(
        const.PATCH_W,
        ((last_col - first_col + const.PATCH_W - 1) // const.PATCH_W) * const.PATCH_W,
    )

    img = torch.from_numpy(grid[:, first_col : first_col + grid_w]).float().unsqueeze(0)
    img = img / 255.0
    img = (img - const.MEAN) / const.STD

    return img


# ── dataset ───────────────────────────────────────────────────────────────────


class PredictiveDataset(Dataset):
    def __init__(
        self,
        regime: str,
        modality: const.Modality,
        split: str | None = None,
        sib200_cache_dir: str | Path = const.SIB200_DIR,
    ):
        assert regime in const.REGIMES, f"{regime!r} not in REGIMES"

        if split is not None and split not in const.SIB200_SPLITS:
            raise ValueError(
                f"Unsupported split {split!r}. Expected one of {const.SIB200_SPLITS}."
            )

        self.regime = regime
        self.modality = modality
        self.split = split
        self.max_source_rate = max_source_rate_for_regime(regime, modality)
        self.sib200_cache_dir = Path(sib200_cache_dir)

        self.label_mapping = load_label_mapping(self.sib200_cache_dir)
        self.index_to_label = load_index_to_label(self.sib200_cache_dir)
        self.num_classes = len(self.label_mapping)

        label_ids = sorted(set(self.label_mapping.values()))
        expected_ids = list(range(self.num_classes))
        if label_ids != expected_ids:
            raise ValueError(
                f"Expected label ids to be contiguous {expected_ids}, "
                f"got {label_ids}"
            )

        self.languages = list(const.REGIMES[regime].items())
        # Each entry: (sib_code, (tok_name, lang_code))

        self.sp: spm.SentencePieceProcessor | None = None
        if modality == const.Modality.TOKEN:
            tok_name = self.languages[0][1][0]
            self.sp = spm.SentencePieceProcessor()
            self.sp.load(str(const.TOKENIZERS_DIR / f"{tok_name}.model"))  # type: ignore

        self.examples: list[tuple[torch.Tensor, int]] = []
        self.keys: list[str] = []
        self.example_languages: list[tuple[str, str]] = []

        for sib_code, (_, lang_code) in self.languages:
            texts = load_sib200(
                sib_code,
                cache_dir=self.sib200_cache_dir,
                split=split,
            )

            missing_labels = set(texts) - set(self.index_to_label)
            if missing_labels:
                example = sorted(missing_labels, key=_sib_key_sort_key)[0]
                raise ValueError(
                    f"Missing labels for {len(missing_labels)} examples "
                    f"in sib_code={sib_code!r}, split={split!r}. "
                    f"First missing key: {example!r}"
                )

            for index_id in sorted(texts, key=_sib_key_sort_key):
                text = texts[index_id]
                label = int(self.index_to_label[index_id])

                if label < 0 or label >= self.num_classes:
                    raise ValueError(
                        f"Invalid label {label} for index_id={index_id!r}. "
                        f"Expected 0 <= label < {self.num_classes}."
                    )

                seq = self._make_sequence(
                    text=text,
                    lang_code=lang_code,  # type: ignore
                    index_id=index_id,
                )
                self.examples.append((seq, label))
                self.keys.append(index_id)
                self.example_languages.append((sib_code, lang_code))

        self._validate_lengths()

    def _make_sequence(
        self,
        text: str,
        lang_code: Language,
        index_id: str,
    ) -> torch.Tensor:
        match self.modality:
            case const.Modality.TOKEN:
                assert self.sp is not None
                ids = self.sp.encode(text)  # type: ignore
                if not ids:
                    raise ValueError(f"Empty token sequence for key={index_id!r}.")
                return torch.tensor(ids, dtype=torch.long)

            case const.Modality.BYTE:
                ids = list(text.encode("utf-8"))
                if not ids:
                    raise ValueError(f"Empty byte sequence for key={index_id!r}.")
                return torch.tensor(ids, dtype=torch.long)

            case const.Modality.PIXEL:
                return _render(text, lang_code)

            case _:
                raise ValueError(f"Unsupported modality: {self.modality!r}")

    def _validate_lengths(self) -> None:
        too_long: list[tuple[int, str, str, str, int]] = []

        for idx, (sequence, _) in enumerate(self.examples):
            length = _sequence_source_length(sequence)

            if length > self.max_source_rate:
                key = self.keys[idx]
                sib_code, lang_code = self.example_languages[idx]
                too_long.append((idx, key, sib_code, lang_code, length))

                if len(too_long) >= 5:
                    break

        if too_long:
            examples = "; ".join(
                f"idx={idx}, key={key!r}, sib_code={sib_code!r}, "
                f"lang_code={lang_code!r}, length={length}"
                for idx, key, sib_code, lang_code, length in too_long
            )
            raise ValueError(
                f"Some {self.regime}/{_modality_rate_name(self.modality)} "
                f"sequences exceed configured max_source_rate={self.max_source_rate}: "
                f"{examples}"
            )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        return self.examples[idx]

    def collate(
        self,
        batch: list[tuple[torch.Tensor, int]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Collate using this dataset's fixed regime/modality length."""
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
                raise AttributeError("pixel modality has no vocab_size")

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


# ── collation ─────────────────────────────────────────────────────────────────


def _sequence_source_length(sequence: torch.Tensor) -> int:
    if sequence.dim() == 1:
        return len(sequence)

    return sequence.shape[2] // const.PATCH_W


def make_collate(regime: str, modality: const.Modality) -> Callable:
    """Return a fixed-length predictive collate_fn for DataLoader."""
    return lambda batch: collate(
        batch,
        pad_to=max_source_rate_for_regime(regime, modality),
    )


def collate(
    batch: list[tuple[torch.Tensor, int]], pad_to: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sequences = [sequence for sequence, _ in batch]
    labels = torch.tensor([label for _, label in batch], dtype=torch.long)

    B = len(sequences)

    if sequences[0].dim() == 1:
        max_len = pad_to

        inputs = torch.zeros(B, max_len, dtype=torch.long)
        mask = torch.zeros(B, max_len, dtype=torch.long)

        for i, sequence in enumerate(sequences):
            T = len(sequence)
            if T > max_len:
                raise ValueError(
                    f"Sequence length {T} exceeds padded length {max_len}."
                )

            inputs[i, :T] = sequence
            mask[i, :T] = 1

        return inputs, mask, labels

    # pixel: image tensors are already centered as (image / 255 - MEAN) / STD, so
    # padding must use the centered value of an all-zero background.
    T = pad_to
    max_w = T * const.PATCH_W

    inputs = torch.full((B, 1, const.PATCH_H, max_w), (0.0 - const.MEAN) / const.STD)
    mask = torch.zeros(B, T, dtype=torch.long)

    for i, image in enumerate(sequences):
        W = image.shape[2]
        if W > max_w:
            raise ValueError(
                f"Rendered width {W} exceeds padded width {max_w} ({T} patches)."
            )

        inputs[i, :, :, :W] = image
        mask[i, : W // const.PATCH_W] = 1

    return inputs, mask, labels

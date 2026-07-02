from enum import Enum
from pathlib import Path

MAX_SEQ_LEN = 1024
ROPE_THETA = 10_000.0

TOKEN_VOCAB = 32_000
BYTE_VOCAB = 256
PATCH_H = 36
PATCH_W = 32

MEAN, STD = 0.09, 0.25


class Modality(str, Enum):
    TOKEN = "token"
    BYTE = "byte"
    PIXEL = "pixel"


MODALITY_TO_SOURCE_RATE_NAME: dict[Modality, str] = {
    Modality.TOKEN: "tokens",
    Modality.BYTE: "bytes",
    Modality.PIXEL: "patches",
}


# Maps regime name -> {sib200_lang_code: (tokenizer_name, renderer_lang_code)}
REGIMES: dict[str, dict[str, tuple[str, str]]] = {
    "english": {
        "eng_Latn": ("eng", "en"),
    },
    "chinese": {
        "zho_Hans": ("cmn", "zh"),
    },
    "latin5": {
        "eng_Latn": ("latin5", "en"),
        "spa_Latn": ("latin5", "es"),
        "tur_Latn": ("latin5", "tr"),
        "ind_Latn": ("latin5", "id"),
        "swh_Latn": ("latin5", "sw"),
    },
    "cyrillic5": {
        "rus_Cyrl": ("cyrillic", "ru"),
        "bul_Cyrl": ("cyrillic", "bg"),
        "ukr_Cyrl": ("cyrillic", "uk"),
        "srp_Cyrl": ("cyrillic", "sr"),
        "kaz_Cyrl": ("cyrillic", "kk"),
    },
    "multiscript5": {
        "eng_Latn": ("multiscript", "en"),
        "rus_Cyrl": ("multiscript", "ru"),
        "arb_Arab": ("multiscript", "ar"),
        "hin_Deva": ("multiscript", "hi"),
        "zho_Hans": ("multiscript", "zh"),
    },
}

MULTILINGUAL_REGIMES = {"latin5", "cyrillic5", "multiscript5"}
REGIME_ORDER = ["english", "chinese", "latin5", "cyrillic5", "multiscript5"]

TOKENIZERS_DIR = Path("tokenizers")
SIB200_DIR = Path("data/sib200")

SIB200_ALL_SPLITS_FILENAME = "train_validation_test.json"
SIB200_SPLITS = ("train", "validation", "test")
INDEX_TO_LABEL_FILENAME = "index_to_label.json"
LABEL_MAPPING_FILENAME = "label_mapping.json"
SIB200_NUM_CLASSES = 7
SPLIT_ORDER = {split: i for i, split in enumerate(SIB200_SPLITS)}

MAX_SOURCE_RATES: dict[str, int] = {
    "english|eng_Latn|tokens": 122,
    "english|eng_Latn|bytes": 368,
    "english|eng_Latn|patches": 81,
    "chinese|zho_Hans|tokens": 195,
    "chinese|zho_Hans|bytes": 292,
    "chinese|zho_Hans|patches": 54,
    "latin5|eng_Latn|tokens": 133,
    "latin5|eng_Latn|bytes": 368,
    "latin5|eng_Latn|patches": 81,
    "latin5|spa_Latn|tokens": 137,
    "latin5|spa_Latn|bytes": 404,
    "latin5|spa_Latn|patches": 87,
    "latin5|tur_Latn|tokens": 127,
    "latin5|tur_Latn|bytes": 411,
    "latin5|tur_Latn|patches": 84,
    "latin5|ind_Latn|tokens": 116,
    "latin5|ind_Latn|bytes": 353,
    "latin5|ind_Latn|patches": 80,
    "latin5|swh_Latn|tokens": 124,
    "latin5|swh_Latn|bytes": 384,
    "latin5|swh_Latn|patches": 87,
    "cyrillic5|rus_Cyrl|tokens": 157,
    "cyrillic5|rus_Cyrl|bytes": 649,
    "cyrillic5|rus_Cyrl|patches": 88,
    "cyrillic5|bul_Cyrl|tokens": 150,
    "cyrillic5|bul_Cyrl|bytes": 654,
    "cyrillic5|bul_Cyrl|patches": 90,
    "cyrillic5|ukr_Cyrl|tokens": 146,
    "cyrillic5|ukr_Cyrl|bytes": 624,
    "cyrillic5|ukr_Cyrl|patches": 82,
    "cyrillic5|srp_Cyrl|tokens": 187,
    "cyrillic5|srp_Cyrl|bytes": 640,
    "cyrillic5|srp_Cyrl|patches": 86,
    "cyrillic5|kaz_Cyrl|tokens": 154,
    "cyrillic5|kaz_Cyrl|bytes": 708,
    "cyrillic5|kaz_Cyrl|patches": 99,
    "multiscript5|eng_Latn|tokens": 161,
    "multiscript5|eng_Latn|bytes": 368,
    "multiscript5|eng_Latn|patches": 81,
    "multiscript5|rus_Cyrl|tokens": 167,
    "multiscript5|rus_Cyrl|bytes": 649,
    "multiscript5|rus_Cyrl|patches": 88,
    "multiscript5|arb_Arab|tokens": 143,
    "multiscript5|arb_Arab|bytes": 579,
    "multiscript5|arb_Arab|patches": 61,
    "multiscript5|hin_Deva|tokens": 168,
    "multiscript5|hin_Deva|bytes": 983,
    "multiscript5|hin_Deva|patches": 67,
    "multiscript5|zho_Hans|tokens": 202,
    "multiscript5|zho_Hans|bytes": 292,
    "multiscript5|zho_Hans|patches": 54,
}

import argparse
import json
import math
import statistics
from itertools import groupby
from pathlib import Path

import datasets
import sentencepiece as spm

from ruf import constants as const
from ruf.rendering import BitmapTextRendererCore


def count_bytes(text: str) -> int:
    return len(text.encode("utf-8"))


def count_chars(text: str) -> int:
    return len(text)


def count_tokens(text: str, sp: spm.SentencePieceProcessor) -> int:
    return len(sp.encode(text))  # type: ignore


def count_patches(text: str, core: BitmapTextRendererCore) -> int:
    _, g_positions, _ = core.get_harfbuzz_layout(text)
    total_width = sum(gp.x_advance // 64 for gp in g_positions)
    return math.ceil(total_width / const.PATCH_W) if total_width > 0 else 0


def load_sib200(
    sib_codes: list[str],
    splits: tuple[str, ...] = ("train", "validation", "test"),
    overwrite_cache: bool = False,
) -> dict[str, dict[str, str]]:
    const.SIB200_DIR.mkdir(parents=True, exist_ok=True)

    split_tag = "_".join(splits)
    result: dict[str, dict[str, str]] = {}

    for code in sib_codes:
        cache = const.SIB200_DIR / f"{code}.{split_tag}.json"

        if cache.exists() and not overwrite_cache:
            result[code] = json.loads(cache.read_text())
            continue

        print(f"  downloading {code} [{', '.join(splits)}] ...")

        combined: dict[str, str] = {}
        for split in splits:
            ds = datasets.load_dataset("Davlan/sib200", code, split=split)
            for row in ds:
                # Prefix the split to prevent collisions across train/validation/test.
                sent_id = f"{split}:{row['index_id']}"  # type: ignore
                combined[sent_id] = row["text"]  # type: ignore

        result[code] = combined
        cache.write_text(json.dumps(combined, ensure_ascii=False, indent=2))

    return result


def compute_rates(
    splits: tuple[str, ...] = ("train", "validation", "test"),
    overwrite_cache: bool = False,
) -> list[dict]:
    tok_names = {tok for langs in const.REGIMES.values() for tok, _ in langs.values()}
    tokenizers: dict[str, spm.SentencePieceProcessor] = {}
    for name in tok_names:
        sp = spm.SentencePieceProcessor()
        sp.load(str(const.TOKENIZERS_DIR / f"{name}.model"))  # type: ignore
        tokenizers[name] = sp

    renderer_langs = {
        renderer_lang
        for regime_langs in const.REGIMES.values()
        for _, renderer_lang in regime_langs.values()
    }
    renderer_cores = {
        lang: BitmapTextRendererCore(lang_code=lang, max_grid_width=8192)  # type: ignore
        for lang in renderer_langs
    }

    all_sib_codes = sorted(
        {
            sib_code
            for regime_langs in const.REGIMES.values()
            for sib_code in regime_langs
        }
    )

    print("Loading sib200 ...")
    sib_data = load_sib200(
        all_sib_codes, splits=splits, overwrite_cache=overwrite_cache
    )

    rows: list[dict] = []
    for regime, regime_langs in const.REGIMES.items():
        print(f"Computing rates for regime: {regime}")
        for sib_code, (tok_name, renderer_lang) in regime_langs.items():
            sp = tokenizers[tok_name]
            core = renderer_cores[renderer_lang]
            for sent_id, text in sib_data.get(sib_code, {}).items():
                rows.append(
                    {
                        "regime": regime,
                        "sib_code": sib_code,
                        "index_id": sent_id,
                        "tokens": count_tokens(text, sp),
                        "bytes": count_bytes(text),
                        "chars": count_chars(text),
                        "patches": count_patches(text, core),
                    }
                )

    return rows


def _sep(char: str = "─", width: int = 72) -> str:
    return char * width


def _regime_groups(rows: list[dict]) -> dict[str, dict[str, list[dict]]]:
    """Return {regime: {sib_code: [rows]}} ordered by REGIME_ORDER."""
    by_regime: dict[str, dict[str, list[dict]]] = {r: {} for r in const.REGIME_ORDER}
    for row in rows:
        by_regime[row["regime"]].setdefault(row["sib_code"], []).append(row)
    return by_regime


def subexp1(rows: list[dict]) -> None:
    print("  Subexperiment 1 — Mean source rate per language (mean ± std)")
    print(_sep())
    print(f"  {'lang':<12} {'tokens':>13} {'bytes':>13} {'patches':>13}")
    print(_sep())

    def fmt(g: list[dict]) -> str:
        tok = [r["tokens"] for r in g]
        by = [r["bytes"] for r in g]
        pa = [r["patches"] for r in g]
        return (
            f"{statistics.mean(tok):>7.1f} ±{statistics.stdev(tok):<5.1f} "
            f"{statistics.mean(by):>7.1f} ±{statistics.stdev(by):<5.1f} "
            f"{statistics.mean(pa):>7.1f} ±{statistics.stdev(pa):<5.1f}"
        )

    for i, regime in enumerate(const.REGIME_ORDER):
        lang_groups = _regime_groups(rows)[regime]
        if not lang_groups:
            continue
        if i > 0:
            print()
        all_rows = [r for g in lang_groups.values() for r in g]
        header = f"[{regime}]"
        if len(lang_groups) == 1:
            only = next(iter(lang_groups.values()))
            print(f"  {header:<12} {fmt(only)}")
        else:
            print(f"  {header:<12} {fmt(all_rows)}")
            for sib_code in sorted(lang_groups):
                print(f"  {sib_code:<12} {fmt(lang_groups[sib_code])}")
    print()


def subexp2(rows: list[dict]) -> None:
    print("  Subexperiment 2 — English-normalised source-rate ratios  (lang / eng)")
    print(_sep())
    print(f"  {'lang':<12} {'tokens':>10} {'bytes':>10} {'patches':>10}")
    print(_sep())

    eng_ref = {r["index_id"]: r for r in rows if r["regime"] == "english"}

    def ratios(g: list[dict]) -> tuple[list, list, list]:
        valid = [r for r in g if r["index_id"] in eng_ref]
        eng = [eng_ref[r["index_id"]] for r in valid]
        return (
            [r["tokens"] / e["tokens"] for r, e in zip(valid, eng)],
            [r["bytes"] / e["bytes"] for r, e in zip(valid, eng)],
            [r["patches"] / e["patches"] for r, e in zip(valid, eng)],
        )

    def fmt(tok_r: list, byte_r: list, patch_r: list) -> str:
        return (
            f"{statistics.mean(tok_r):>10.3f} "
            f"{statistics.mean(byte_r):>10.3f} "
            f"{statistics.mean(patch_r):>10.3f}"
        )

    for i, regime in enumerate(const.REGIME_ORDER):
        lang_groups = _regime_groups(rows)[regime]
        if not lang_groups:
            continue
        if i > 0:
            print()
        header = f"[{regime}]"
        all_rows = [r for g in lang_groups.values() for r in g]
        if len(lang_groups) == 1:
            tok_r, byte_r, patch_r = ratios(all_rows)
            if tok_r:
                print(f"  {header:<12} {fmt(tok_r, byte_r, patch_r)}")
        else:
            tok_r, byte_r, patch_r = ratios(all_rows)
            if tok_r:
                print(f"  {header:<12} {fmt(tok_r, byte_r, patch_r)}")
            for sib_code in sorted(lang_groups):
                tok_r, byte_r, patch_r = ratios(lang_groups[sib_code])
                if tok_r:
                    print(f"  {sib_code:<12} {fmt(tok_r, byte_r, patch_r)}")
    print()


def subexp3(rows: list[dict]) -> None:
    print("  Subexperiment 3 — Intra-regime rate dispersion")
    print(_sep())
    print(f"  {'regime':<15} {'tokens':>10} {'bytes':>10} {'patches':>10}")
    print(_sep())

    by_regime = {r: [x for x in rows if x["regime"] == r] for r in const.REGIME_ORDER}

    for regime in const.REGIME_ORDER:
        if regime not in const.MULTILINGUAL_REGIMES:
            continue
        regime_rows = by_regime[regime]
        tok_cvs, byte_cvs, patch_cvs = [], [], []
        for _, sent_grp in groupby(
            sorted(regime_rows, key=lambda r: r["index_id"]),
            key=lambda r: r["index_id"],
        ):
            vals = list(sent_grp)
            if len(vals) < 2:
                continue
            for cvs, field in [
                (tok_cvs, "tokens"),
                (byte_cvs, "bytes"),
                (patch_cvs, "patches"),
            ]:
                rates = [v[field] for v in vals]
                mean = statistics.mean(rates)
                if mean > 0:
                    cvs.append(statistics.stdev(rates) / mean)

        if tok_cvs:
            print(
                f"  {regime:<15} "
                f"{statistics.mean(tok_cvs):>10.3f} "
                f"{statistics.mean(byte_cvs):>10.3f} "
                f"{statistics.mean(patch_cvs):>10.3f}"
            )
    print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute source-rate statistics for SIB200 language regimes."
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "validation", "test"],
        choices=["train", "validation", "test"],
        help="SIB200 splits to combine before computing rates.",
    )
    parser.add_argument(
        "--overwrite-cache",
        action="store_true",
        help="Re-download and overwrite cached SIB200 split-combination files.",
    )
    parser.add_argument(
        "--skip-compute",
        action="store_true",
        help="Skip rate computation and read the existing rates JSON file.",
    )
    parser.add_argument(
        "--out",
        default="rates.json",
        help="Path to the rates JSON file to write/read.",
    )
    parser.add_argument(
        "--subexperiments",
        nargs="+",
        default=["1", "2", "3"],
        choices=["1", "2", "3", "all", "none"],
        help="Which subexperiments to print after loading/computing rates.",
    )
    return parser.parse_args()


def _selected_subexperiments(selected: list[str]) -> set[str]:
    selected_set = set(selected)
    if "all" in selected_set:
        return {"1", "2", "3"}
    if "none" in selected_set:
        return set()
    return selected_set


def main() -> None:
    args = parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.skip_compute:
        rows = json.loads(out_path.read_text())
        print(f"Loaded {len(rows)} rows from {out_path}")
    else:
        rows = compute_rates(
            splits=tuple(args.splits),
            overwrite_cache=args.overwrite_cache,
        )
        out_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2))
        print(f"Saved {len(rows)} rows to {out_path}")

    print()

    selected = _selected_subexperiments(args.subexperiments)
    if "1" in selected:
        subexp1(rows)
    if "2" in selected:
        subexp2(rows)
    if "3" in selected:
        subexp3(rows)


if __name__ == "__main__":
    main()

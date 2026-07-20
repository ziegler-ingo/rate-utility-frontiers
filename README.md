# Rate-Utility Frontiers for Language Encodings

Code and released artifacts for the paper [Rate-Utility Frontiers for Language Encodings: Comparing Tokens, Bytes, and Pixels under Controlled Linguistic Content](https://arxiv.org/abs/2607.16117).

This repository compares three ways of representing the same text:

- subword tokens
- raw UTF-8 bytes
- rendered pixel patches

The central idea is to separate three quantities that are often mixed together in encoding comparisons: how many input positions an encoding creates, how much latent capacity a model is allowed to keep, and which task-relevant information survives compression. The experiments use parallel SIB-200 sentences so the linguistic content is fixed, then sweep a shared bottleneck width to trace rate-utility frontiers.

## What is Included

- `ruf/sourcerate/`: source-rate measurement for tokens, bytes, and rendered patches.
- `ruf/form/`: form-preservation experiments, where a compressed representation must retrieve its own input form.
- `ruf/crossling/`: cross-lingual retrieval experiments, where translations of the same sentence should align after compression.
- `ruf/topic/`: topic-classification experiments on SIB-200 labels.
- `ruf/modules.py`: shared Transformer, attention, adapter, and bottleneck modules.
- `ruf/rendering.py`: lightweight text renderer for pixel inputs.
- `data/sib200/`: reformatted SIB-200 subset used by the experiments.
- `tokenizers/`: SentencePiece tokenizers for the language regimes.
- `typings/`: small local type stubs for optional editor/type-checker support.

## Setup

The experiments were run with Python 3.13.13 and PyTorch 2.12.0+cu126.
See the included `requirements.txt` file for all required packages.

Run commands from the repository root so that relative paths such as `data/sib200` and `tokenizers` resolve correctly.

## Fonts for Pixel Experiments

Pixel experiments require Noto fonts at the paths used by `ruf/rendering.py`. The expected layout is:

```text
fonts/
  Noto_Sans/NotoSans-VariableFont_wdth,wght.ttf
  Noto_Sans_SC/static/NotoSansSC-Regular.ttf
  Noto_Sans_Arabic/NotoSansArabic-VariableFont_wdth,wght.ttf
  Noto_Sans_Devanagari/NotoSansDevanagari-VariableFont_wdth,wght.ttf
```

Download instructions are described in `fonts/README.md`.


## Data

The released data are reformatted from SIB-200. Each included language has a combined `train_validation_test` JSON file with split-prefixed keys such as `train:0`, `validation:0`, and `test:0`. Topic labels are stored in:

- `data/sib200/index_to_label.json`
- `data/sib200/label_mapping.json`

See `data/sib200/README.md` for dataset attribution and license information.

The tokenizers in `tokenizers/` are SentencePiece models for the five language regimes:

- `eng`
- `cmn`
- `latin5`
- `cyrillic`
- `multiscript`


## Running Experiments

The shared model settings used in the released runs are:

- encoder dimension: `256`
- attention heads: `4`
- encoder layers: `6`
- bottleneck length: `1`
- bottleneck widths: `256 128 64 48 32 24 20 16 12 10 8 6 4 2 1`
- seeds: `9109 2943 3127 7081 4517`
- epochs: `200`
- warmup epochs: `15`
- batch size: `32`
- learning rate: `1e-4`
- weight decay: `0.01`
- dropout: `0.1`
- gradient clipping: `1.0`

The examples below run a single configuration. Sweep over regimes, modalities, bottleneck widths, and seeds to reproduce the full grid.

### Source Rates

```bash
python -m ruf.sourcerate.source_rate \
  --out outputs/rates.json
```

### Form Preservation

```bash
python -m ruf.form.train \
  --regime latin5 \
  --modality token \
  --bottleneck-l 1 \
  --bottleneck-d 32 \
  --dim 256 \
  --num-heads 4 \
  --num-enc-layers 6 \
  --seed 9109 \
  --epochs 200 \
  --eval-every 1 \
  --no-stop-epochs 30 \
  --early-stop-patience 30 \
  --warmup-epochs 15 \
  --batch-size 32 \
  --lr 1e-4 \
  --weight-decay 0.01 \
  --dropout-p 0.1 \
  --init-temp 0.07 \
  --grad-clip 1.0 \
  --checkpoint-dir checkpoints/form
```

### Cross-Lingual Retrieval

```bash
python -m ruf.crossling.train \
  --regime multiscript5 \
  --modality byte \
  --bottleneck-l 1 \
  --bottleneck-d 32 \
  --dim 256 \
  --num-heads 4 \
  --num-enc-layers 6 \
  --seed 9109 \
  --epochs 200 \
  --eval-every 1 \
  --no-stop-epochs 30 \
  --early-stop-patience 30 \
  --warmup-epochs 15 \
  --batch-size 32 \
  --lr 1e-4 \
  --weight-decay 0.01 \
  --dropout-p 0.1 \
  --init-temp 0.07 \
  --grad-clip 1.0 \
  --checkpoint-dir checkpoints/crossling
```

### Topic Classification

```bash
python -m ruf.topic.train \
  --regime chinese \
  --modality pixel \
  --bottleneck-l 1 \
  --bottleneck-d 32 \
  --dim 256 \
  --num-heads 4 \
  --num-enc-layers 6 \
  --seed 9109 \
  --epochs 200 \
  --eval-every 1 \
  --no-stop-epochs 30 \
  --early-stop-patience 30 \
  --warmup-epochs 15 \
  --batch-size 32 \
  --lr 1e-4 \
  --weight-decay 0.01 \
  --dropout-p 0.1 \
  --grad-clip 1.0 \
  --checkpoint-dir checkpoints/topic
```

Each training command writes a `config.json`, `train.jsonl`, and `best.pt` under the selected checkpoint directory.

## Citation

If you use our code (renderer or otherwise), please cite the following paper:

```text
@misc{ziegler2026rateutilityfrontierslanguageencodings,
      title={Rate-Utility Frontiers for Language Encodings: Comparing Tokens, Bytes, and Pixels Under Controlled Linguistic Content}, 
      author={Ingo Ziegler and Martin Krebs and Desmond Elliott},
      year={2026},
      eprint={2607.16117},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2607.16117}, 
}
```

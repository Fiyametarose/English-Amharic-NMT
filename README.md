# English–Amharic NMT experiment

[![Tests](https://github.com/Fiyametarose/English-Amharic-NMT/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Fiyametarose/English-Amharic-NMT/actions/workflows/tests.yml)

This repository contains an English-to-Amharic fine-tuning scaffold and a
prepared 2,030-pair slice of the HornMT benchmark corpus. The dataset is
attributed and licensed separately from the repository's MIT-licensed code;
see [`datasets/README.md`](datasets/README.md). No model weights or
independent benchmark result are published.

The recovered historical CSV remains unchanged in the ignored local path
`data/english_amharic_parallel.csv`. After NFC and whitespace normalization,
1,602 of its 1,617 complete unique pairs match HornMT; 15 do not. The historical
file is therefore preserved locally, not redistributed or used for training.
The [historical notebook](notebooks/historical_english_amharic_translation.ipynb)
is an archival copy: its opening author names and student IDs were removed at
request, while the other cells, outputs, plots, and metrics were preserved.
The original notebook in Downloads remains untouched. Its reported BLEU value
of 38.058 is not reproducible from the recovered CSV: it uses an unseeded
row-wise split, refers to 2,500 pairs although the recovered file yields 1,617
complete unique pairs, and passes BLEU references in per-example rather than
corpus-stream form. That value is archival evidence only, not a result claimed
here.

## Model

The training script fine-tunes
[`Helsinki-NLP/opus-mt-en-mul`](https://huggingface.co/Helsinki-NLP/opus-mt-en-mul)
and uses its required `>>amh<<` target-language prefix. The model card lists
Amharic (`amh`) as a supported target language and identifies the model as
Apache-2.0 licensed. The model weights are downloaded from Hugging Face when
training starts and are not committed here.

## Method and architecture

```mermaid
flowchart LR
    CSV[HornMT English–Amharic corpus] --> Clean[Validate, normalize and deduplicate]
    Clean --> Split[Seeded source-grouped internal train validation test split]
    Split --> Tokenize[Tokenizer with target prefix]
    Tokenize --> FineTune[MarianMT fine-tuning]
    FineTune --> Checkpoint[Select using validation loss]
    Checkpoint --> Test[Held-out test predictions]
    Test --> BLEU[SacreBLEU score and signature]
```

The default dataset is `datasets/hornmt_english_amharic.csv`. The script uses
the Amharic `>>amh<<` target prefix,
`DataCollatorForSeq2Seq` padding, deterministic source-grouped splits,
validation-loss checkpoint selection, and corpus-level SacreBLEU evaluation.
BLEU receives detokenized hypotheses and a single corpus reference stream, uses
the SacreBLEU `intl` tokenizer, and records the complete metric signature.
Sentence-level BLEU values are not averaged or presented as corpus BLEU. The
test split is an internal holdout from HornMT, not an independent or official
benchmark evaluation. Duplicate normalized English sources cannot cross split
boundaries, and the test split is not used for model selection.

## My contribution

I replaced the unreproducible notebook workflow with a testable training
scaffold, provenance and license attribution, deterministic leakage-aware
splits, separate cleaned-data output, and a recorded dataset hash and
evaluation configuration. The original notebook and recovered historical CSV
remain untouched locally; the published notebook copy only redacts author
identifiers.

## Dataset provenance and licensing

The public CSV at `datasets/hornmt_english_amharic.csv` contains the complete
2,030 aligned English–Amharic entries from HornMT's `eng.txt` and `amh.txt` at
upstream commit
[`e67b5bc`](https://github.com/asmelashteka/HornMT/commit/e67b5bc341e5893ef1f3f167a5022694c6da76d8).
See the dataset notice for the full citation, DOI, CC BY 4.0 terms, and
preparation details. The paired source files were checked to have 2,030
non-empty lines each. The CSV preserves their row order and text.

To reproduce the CSV from a local checkout of that pinned source:

```powershell
git clone https://github.com/asmelashteka/HornMT.git hornmt-source
git -C hornmt-source checkout e67b5bc341e5893ef1f3f167a5022694c6da76d8
python scripts/prepare_hornmt.py --source-dir hornmt-source\data
```

The historical recovered CSV remains at
`data/english_amharic_parallel.csv` with its original contents and columns:

```text
English Sentence,Amharic Sentence
```

This recovered file is historical only: it is excluded from Git, and its 15
unmatched pairs are not included in the public HornMT CSV. It is not a
replacement for the complete benchmark corpus.

## Setup

Python 3.11 is recommended.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

## Validate and clean

The default command validates and writes a separate cleaned copy of the full
HornMT corpus without downloading a model or training:

```powershell
python train_nmt.py --validate-only
```

To validate the preserved historical file separately, if present locally:

```powershell
python train_nmt.py `
  --dataset data\english_amharic_parallel.csv `
  --cleaned-dataset data\english_amharic_parallel_cleaned.csv `
  --validate-only
```

Validation normalizes Unicode to NFC, collapses whitespace, removes empty
pairs, and deduplicates into a separate ignored file. It reports malformed
records, duplicate pairs, duplicate-source conflicts, and hashes; it does not
alter either original CSV or establish independent benchmark performance.

## Fine-tune and evaluate

```powershell
python train_nmt.py `
  --dataset datasets\hornmt_english_amharic.csv `
  --cleaned-dataset datasets\hornmt_english_amharic_cleaned.csv `
  --dataset-source "HornMT (2022), DOI: 10.5281/zenodo.6369442" `
  --dataset-license "CC BY 4.0" `
  --output-dir trained_model `
  --seed 42 `
  --epochs 3
```

Training uses the source-attributed HornMT corpus. The deterministic
source-grouped split reserves training, validation, and internal test data;
the model is selected using validation loss and SacreBLEU is reported on the
internal test split only. This is not an independent evaluation on the
benchmark. The script records raw and cleaned hashes, source/license, quality
counts, split sizes, seed, configuration, and metrics in
`trained_model/evaluation.json`. No experimental score is claimed until a
training run completes and is reviewed.

## Tests

```powershell
pytest -q
```

The tests use small synthetic sentence pairs and do not download a model or
send any text to a service.

## Development provenance

This repository was initialized from the reviewed source at original commit `06de269725cfd9618e2797087a9a33c34648fb5b`. The original history records GitHub Copilot assistance. Dataset attribution, licensing, and evaluation limitations are preserved.

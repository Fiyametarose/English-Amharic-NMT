"""Reproducible English-to-Amharic fine-tuning scaffold."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import unicodedata
from collections import defaultdict
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

MODEL_ID = "Helsinki-NLP/opus-mt-en-mul"
TARGET_LANGUAGE_TOKEN = ">>amh<<"
SOURCE_COLUMN = "English Sentence"
TARGET_COLUMN = "Amharic Sentence"
DEFAULT_DATASET_PATH = Path("datasets/hornmt_english_amharic.csv")


def format_source_sentence(sentence: str) -> str:
    return f"{TARGET_LANGUAGE_TOKEN} {sentence.strip()}"


def _normalize_sentence(sentence: str) -> str:
    return " ".join(unicodedata.normalize("NFC", sentence).split())


def prepare_parallel_csv(path: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    rows: list[dict[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    targets_by_source: dict[str, set[str]] = defaultdict(set)
    rows_read = 0
    empty_pairs = 0
    incomplete_pairs = 0
    duplicate_pairs = 0

    try:
        with path.open(encoding="utf-8-sig", newline="") as dataset_file:
            reader = csv.reader(dataset_file, strict=True)
            try:
                header = next(reader)
            except StopIteration as exc:
                raise ValueError("Dataset CSV is empty.") from exc
            expected_header = [SOURCE_COLUMN, TARGET_COLUMN]
            if header != expected_header:
                raise ValueError(
                    "Dataset columns must be exactly "
                    f"{', '.join(expected_header)} in that order."
                )

            for line_number, row in enumerate(reader, start=2):
                if len(row) != len(expected_header):
                    raise ValueError(
                        f"Malformed CSV record at line {line_number}: "
                        f"expected 2 fields, found {len(row)}."
                    )
                rows_read += 1
                source, target = (_normalize_sentence(field) for field in row)
                if not source and not target:
                    empty_pairs += 1
                    continue
                if not source or not target:
                    incomplete_pairs += 1
                    continue

                pair = (source, target)
                if pair in seen_pairs:
                    duplicate_pairs += 1
                    continue
                seen_pairs.add(pair)
                targets_by_source[source.casefold()].add(target)
                rows.append({SOURCE_COLUMN: source, TARGET_COLUMN: target})
    except csv.Error as exc:
        raise ValueError(
            f"Malformed CSV near line {reader.line_num}: {exc}"
        ) from exc

    frame = pd.DataFrame(rows, columns=[SOURCE_COLUMN, TARGET_COLUMN])
    if frame.empty:
        raise ValueError("Dataset contains no non-empty parallel sentence pairs.")
    if frame[SOURCE_COLUMN].str.casefold().nunique() < 3:
        raise ValueError("Dataset must contain at least three unique English sources.")

    quality = {
        "rows_read": rows_read,
        "empty_pairs_removed": empty_pairs,
        "incomplete_pairs_removed": incomplete_pairs,
        "duplicate_pairs_removed": duplicate_pairs,
        "rows_after_cleaning": len(frame),
        "unique_sources": frame[SOURCE_COLUMN].str.casefold().nunique(),
        "sources_with_multiple_targets": sum(
            len(targets) > 1 for targets in targets_by_source.values()
        ),
    }
    return frame, quality


def load_parallel_csv(path: Path) -> pd.DataFrame:
    frame, _ = prepare_parallel_csv(path)
    return frame


def _cleaned_path_for(dataset_path: Path) -> Path:
    return dataset_path.with_name(
        f"{dataset_path.stem}_cleaned{dataset_path.suffix}"
    )


def clean_and_save_parallel_csv(
    dataset_path: Path, cleaned_dataset_path: Path
) -> tuple[pd.DataFrame, dict[str, int | str]]:
    if dataset_path.resolve() == cleaned_dataset_path.resolve():
        raise ValueError("Cleaned data must be saved separately from the original.")

    frame, quality = prepare_parallel_csv(dataset_path)
    cleaned_dataset_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(cleaned_dataset_path, index=False, encoding="utf-8")
    quality["input_sha256"] = _dataset_sha256(dataset_path)
    quality["cleaned_sha256"] = _dataset_sha256(cleaned_dataset_path)
    return frame, quality


def calculate_bleu(
    hypotheses: list[str], references: list[str]
) -> tuple[float, str]:
    """Score detokenized hypotheses against one corpus-level reference stream."""
    from sacrebleu.metrics import BLEU

    if not hypotheses:
        raise ValueError("BLEU requires at least one hypothesis.")
    if len(hypotheses) != len(references):
        raise ValueError("Hypotheses and references must have equal lengths.")
    metric = BLEU(tokenize="intl")
    score = metric.corpus_score(hypotheses, [references])
    return score.score, str(metric.get_signature())


def split_dataset(
    frame: pd.DataFrame, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create deterministic 80/10/10 splits without source-sentence leakage."""
    groups = frame[SOURCE_COLUMN].str.casefold()
    train_validation_split = GroupShuffleSplit(
        n_splits=1, test_size=0.1, random_state=seed
    )
    train_validation_indices, test_indices = next(
        train_validation_split.split(frame, groups=groups)
    )
    train_validation = frame.iloc[train_validation_indices].reset_index(drop=True)
    test = frame.iloc[test_indices].reset_index(drop=True)

    validation_split = GroupShuffleSplit(
        n_splits=1, test_size=1 / 9, random_state=seed
    )
    train_indices, validation_indices = next(
        validation_split.split(
            train_validation,
            groups=train_validation[SOURCE_COLUMN].str.casefold(),
        )
    )
    train = train_validation.iloc[train_indices].reset_index(drop=True)
    validation = train_validation.iloc[validation_indices].reset_index(drop=True)
    if not train.empty and not validation.empty and not test.empty:
        return train, validation, test
    raise ValueError("Dataset is too small to create non-empty train/validation/test splits.")


def _dataset_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as dataset_file:
        for chunk in iter(lambda: dataset_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def train(
    dataset_path: Path,
    dataset_source: str,
    dataset_license: str,
    output_dir: Path,
    cleaned_dataset_path: Path | None = None,
    seed: int = 42,
    epochs: int = 3,
    max_length: int = 128,
) -> dict:
    import torch
    from datasets import Dataset
    from transformers import (
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        MarianMTModel,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        set_seed,
    )

    if not dataset_source.strip() or not dataset_license.strip():
        raise ValueError("Dataset source and verified license are required for training.")

    cleaned_dataset_path = cleaned_dataset_path or _cleaned_path_for(dataset_path)
    frame, data_quality = clean_and_save_parallel_csv(
        dataset_path, cleaned_dataset_path
    )
    train_frame, validation_frame, test_frame = split_dataset(frame, seed=seed)
    set_seed(seed)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = MarianMTModel.from_pretrained(MODEL_ID)

    def tokenize_batch(batch: dict) -> dict:
        source_texts = [
            format_source_sentence(sentence)
            for sentence in batch[SOURCE_COLUMN]
        ]
        encoded = tokenizer(
            source_texts,
            max_length=max_length,
            truncation=True,
        )
        encoded["labels"] = tokenizer(
            text_target=batch[TARGET_COLUMN],
            max_length=max_length,
            truncation=True,
        )["input_ids"]
        return encoded

    def as_dataset(split: pd.DataFrame) -> Dataset:
        return Dataset.from_pandas(
            split[[SOURCE_COLUMN, TARGET_COLUMN]],
            preserve_index=False,
        ).map(tokenize_batch, batched=True, remove_columns=[SOURCE_COLUMN, TARGET_COLUMN])

    train_dataset = as_dataset(train_frame)
    validation_dataset = as_dataset(validation_frame)
    test_dataset = as_dataset(test_frame)

    sacrebleu_signature = ""

    def compute_metrics(eval_prediction) -> dict[str, float]:
        nonlocal sacrebleu_signature
        predictions = eval_prediction.predictions
        if isinstance(predictions, tuple):
            predictions = predictions[0]
        labels = eval_prediction.label_ids.copy()
        labels[labels == -100] = tokenizer.pad_token_id
        decoded_predictions = tokenizer.batch_decode(
            predictions, skip_special_tokens=True
        )
        decoded_references = tokenizer.batch_decode(labels, skip_special_tokens=True)
        bleu_score, sacrebleu_signature = calculate_bleu(
            decoded_predictions, decoded_references
        )
        return {"sacrebleu": bleu_score}

    output_dir.mkdir(parents=True, exist_ok=True)
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        learning_rate=3e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=epochs,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        predict_with_generate=True,
        generation_max_length=max_length,
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=seed,
        data_seed=seed,
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    validation_metrics = trainer.evaluate(
        eval_dataset=validation_dataset,
        metric_key_prefix="validation",
    )
    test_metrics = trainer.predict(
        test_dataset,
        metric_key_prefix="test",
    ).metrics
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(output_dir)

    report = {
        "model_id": MODEL_ID,
        "target_language": "Amharic",
        "target_language_token": TARGET_LANGUAGE_TOKEN,
        "evaluation_protocol": {
            "scope": "internal held-out split from the supplied corpus",
            "split_strategy": "source-grouped 80/10/10",
            "independent_benchmark_evaluation": False,
            "test_split_used_for_model_selection": False,
        },
        "dataset_source": dataset_source,
        "dataset_license": dataset_license,
        "dataset_sha256": _dataset_sha256(dataset_path),
        "cleaned_dataset_sha256": _dataset_sha256(cleaned_dataset_path),
        "cleaned_dataset_path": str(cleaned_dataset_path),
        "data_quality": data_quality,
        "dataset_rows_after_cleaning": len(frame),
        "sacrebleu_signature": sacrebleu_signature,
        "split_rows": {
            "train": len(train_frame),
            "validation": len(validation_frame),
            "test": len(test_frame),
        },
        "seed": seed,
        "epochs": epochs,
        "max_length": max_length,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
    }
    (output_dir / "evaluation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--cleaned-dataset", type=Path)
    parser.add_argument("--dataset-source")
    parser.add_argument("--dataset-license")
    parser.add_argument("--output-dir", type=Path, default=Path("trained_model"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate and clean the local CSV without downloading or training a model.",
    )
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive.")
    if args.max_length < 8:
        parser.error("--max-length must be at least 8.")
    cleaned_dataset_path = args.cleaned_dataset or _cleaned_path_for(args.dataset)

    if args.validate_only:
        _, quality = clean_and_save_parallel_csv(
            args.dataset, cleaned_dataset_path
        )
        print(
            json.dumps(
                {
                    "dataset_path": str(args.dataset),
                    "cleaned_dataset_path": str(cleaned_dataset_path),
                    "quality": quality,
                    "semantic_alignment_verified": False,
                },
                indent=2,
            )
        )
        return

    if not args.dataset_source or not args.dataset_license:
        parser.error(
            "Training requires --dataset-source and a verified --dataset-license."
        )

    train(
        dataset_path=args.dataset,
        dataset_source=args.dataset_source.strip(),
        dataset_license=args.dataset_license.strip(),
        output_dir=args.output_dir,
        cleaned_dataset_path=cleaned_dataset_path,
        seed=args.seed,
        epochs=args.epochs,
        max_length=args.max_length,
    )


if __name__ == "__main__":
    main()

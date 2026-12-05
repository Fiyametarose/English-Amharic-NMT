import hashlib

import pandas as pd
import pytest

from train_nmt import (
    SOURCE_COLUMN,
    calculate_bleu,
    clean_and_save_parallel_csv,
    format_source_sentence,
    load_parallel_csv,
    split_dataset,
)
from scripts.prepare_hornmt import prepare_hornmt


def test_source_sentence_gets_amharic_target_prefix():
    assert format_source_sentence("  Good morning.  ") == ">>amh<< Good morning."


def test_loader_cleans_blanks_and_duplicate_pairs(tmp_path):
    rows = [
        {"English Sentence": f"Source {i}", "Amharic Sentence": f"Target {i}"}
        for i in range(20)
    ]
    rows.extend(
        [
            {"English Sentence": " ", "Amharic Sentence": "empty"},
            {"English Sentence": "Source 0", "Amharic Sentence": "Target 0"},
        ]
    )
    path = tmp_path / "synthetic.csv"
    pd.DataFrame(rows).to_csv(path, index=False)

    cleaned = load_parallel_csv(path)

    assert len(cleaned) == 20
    assert not cleaned.isna().any().any()


def test_cleaning_writes_separate_csv_and_preserves_original(tmp_path):
    source_path = tmp_path / "english_amharic_parallel.csv"
    cleaned_path = tmp_path / "english_amharic_parallel_cleaned.csv"
    source_path.write_text(
        "English Sentence,Amharic Sentence\n"
        "Source 0,Target 0\n"
        ",\n"
        "Source 0,Target 0\n"
        "Source 1,Target 1\n"
        "Source 2,Target 2\n",
        encoding="utf-8",
    )
    original_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()

    cleaned, quality = clean_and_save_parallel_csv(source_path, cleaned_path)

    assert quality["empty_pairs_removed"] == 1
    assert quality["duplicate_pairs_removed"] == 1
    assert quality["rows_after_cleaning"] == 3
    assert list(pd.read_csv(cleaned_path).columns) == [
        "English Sentence",
        "Amharic Sentence",
    ]
    assert len(cleaned) == 3
    assert hashlib.sha256(source_path.read_bytes()).hexdigest() == original_hash


def test_loader_rejects_malformed_records(tmp_path):
    path = tmp_path / "malformed.csv"
    path.write_text(
        "English Sentence,Amharic Sentence\nSource,Target,Unexpected\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Malformed CSV record at line 2"):
        load_parallel_csv(path)


def test_split_is_deterministic_and_groups_duplicate_sources():
    rows = [
        {"English Sentence": f"Source {i}", "Amharic Sentence": f"Target {i}"}
        for i in range(30)
    ]
    rows.append(
        {"English Sentence": "Source 0", "Amharic Sentence": "Alternate target"}
    )
    frame = pd.DataFrame(rows)

    first = split_dataset(frame, seed=17)
    second = split_dataset(frame, seed=17)

    assert [part[SOURCE_COLUMN].tolist() for part in first] == [
        part[SOURCE_COLUMN].tolist() for part in second
    ]
    source_groups = [
        set(part[SOURCE_COLUMN].str.casefold())
        for part in first
    ]
    assert source_groups[0].isdisjoint(source_groups[1])
    assert source_groups[0].isdisjoint(source_groups[2])
    assert source_groups[1].isdisjoint(source_groups[2])


def test_loader_requires_both_parallel_text_columns(tmp_path):
    path = tmp_path / "invalid.csv"
    pd.DataFrame({"English Sentence": ["hello"]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match="Amharic Sentence"):
        load_parallel_csv(path)


def test_cleaning_normalizes_unicode_and_collapses_whitespace(tmp_path):
    path = tmp_path / "unicode.csv"
    path.write_text(
        "English Sentence,Amharic Sentence\n"
        "Cafe\u0301   source,Target 0\n"
        "Café source,Target 0\n"
        "Source 1,Target 1\n"
        "Source 2,Target 2\n",
        encoding="utf-8",
    )

    cleaned = load_parallel_csv(path)

    assert len(cleaned) == 3
    assert cleaned.iloc[0][SOURCE_COLUMN] == "Café source"


def test_hornmt_preparation_preserves_all_aligned_rows_and_headers(tmp_path):
    source_dir = tmp_path / "hornmt"
    source_dir.mkdir()
    english = [f"English {index}" for index in range(2030)]
    amharic = [f"አማርኛ {index}" for index in range(2030)]
    (source_dir / "eng.txt").write_text("\n".join(english) + "\n", encoding="utf-8")
    (source_dir / "amh.txt").write_text("\n".join(amharic) + "\n", encoding="utf-8")
    output_path = tmp_path / "hornmt.csv"

    result = prepare_hornmt(source_dir, output_path)

    prepared = pd.read_csv(output_path)
    assert result["rows"] == 2030
    assert list(prepared.columns) == ["English Sentence", "Amharic Sentence"]
    assert prepared.iloc[0].tolist() == [english[0], amharic[0]]
    assert prepared.iloc[-1].tolist() == [english[-1], amharic[-1]]


def test_hornmt_preparation_rejects_misaligned_or_incomplete_sources(tmp_path):
    source_dir = tmp_path / "hornmt"
    source_dir.mkdir()
    (source_dir / "eng.txt").write_text("English\n", encoding="utf-8")
    (source_dir / "amh.txt").write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="same number of entries"):
        prepare_hornmt(source_dir, tmp_path / "hornmt.csv")

    (source_dir / "amh.txt").write_text("አማርኛ\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Expected 2030 aligned HornMT entries"):
        prepare_hornmt(source_dir, tmp_path / "hornmt.csv")

    (source_dir / "eng.txt").write_text("English\n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="contains an empty entry"):
        prepare_hornmt(source_dir, tmp_path / "hornmt.csv")


def test_bleu_uses_a_corpus_reference_stream_and_international_tokenizer():
    score, signature = calculate_bleu(
        ["A complete translation.", "A second translation."],
        ["A complete translation.", "A second translation."],
    )

    assert score > 0
    assert "nrefs:1" in signature
    assert "tok:intl" in signature

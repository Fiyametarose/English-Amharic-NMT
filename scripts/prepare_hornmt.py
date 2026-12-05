"""Prepare the published English–Amharic slice from a local HornMT checkout."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

EXPECTED_ROWS = 2030
OUTPUT_PATH = Path("datasets/hornmt_english_amharic.csv")


def _read_lines(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"HornMT source file not found: {path}")
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if any(not line.strip() for line in lines):
        raise ValueError(f"HornMT source file contains an empty entry: {path}")
    return lines


def prepare_hornmt(source_dir: Path, output_path: Path = OUTPUT_PATH) -> dict[str, str | int]:
    english = _read_lines(source_dir / "eng.txt")
    amharic = _read_lines(source_dir / "amh.txt")
    if len(english) != len(amharic):
        raise ValueError(
            "HornMT English and Amharic files must have the same number of entries."
        )
    if len(english) != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS} aligned HornMT entries, found {len(english)}."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.writer(output_file, lineterminator="\n")
        writer.writerow(["English Sentence", "Amharic Sentence"])
        writer.writerows(zip(english, amharic))

    digest = hashlib.sha256(output_path.read_bytes()).hexdigest()
    return {"rows": len(english), "sha256": digest, "output": str(output_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        required=True,
        help="Path to the HornMT data directory containing eng.txt and amh.txt.",
    )
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    print(json.dumps(prepare_hornmt(args.source_dir, args.output), indent=2))


if __name__ == "__main__":
    main()

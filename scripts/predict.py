"""Classify image files from the command line with the app's CIFAR-10 model.

    python scripts/predict.py photo.jpg other.png
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from classify import Prediction, load_cifar_backend, load_image  # noqa: E402


def format_prediction(path: Path, prediction: Prediction) -> str:
    """One line per file: label, probability and a note when the model is unsure."""
    line = f"{path}: {prediction.label} ({prediction.confidence:.2%})"
    if prediction.low_confidence:
        line += " [tidak yakin]"
    return line


def classify_file(backend, path: Path) -> Prediction:
    """Decode a file exactly as the app decodes an upload, then predict."""
    return backend.predict(load_image(path.read_bytes()))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Klasifikasikan berkas gambar dari terminal.")
    parser.add_argument("images", nargs="+", type=Path, help="Berkas JPG, PNG, atau WEBP.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    backend = load_cifar_backend()
    for path in args.images:
        print(format_prediction(path, classify_file(backend, path)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

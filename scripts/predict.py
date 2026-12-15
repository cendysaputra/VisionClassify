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


def format_prediction(path: Path, prediction: Prediction, top: int = 1) -> str:
    """Label, probability and an unsure note, then the next guesses when top > 1."""
    line = f"{path}: {prediction.label} ({prediction.confidence:.2%})"
    if prediction.low_confidence:
        line += " [tidak yakin]"
    for rank, item in enumerate(prediction.ranking[1:top], start=2):
        line += f"\n  {rank}. {item.label} ({item.probability:.2%})"
    return line


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("harus 1 atau lebih")
    return value


def classify_file(backend, path: Path) -> Prediction:
    """Decode a file exactly as the app decodes an upload, then predict."""
    return backend.predict(load_image(path.read_bytes()))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Klasifikasikan berkas gambar dari terminal.")
    parser.add_argument("images", nargs="+", type=Path, help="Berkas JPG, PNG, atau WEBP.")
    parser.add_argument(
        "--top", type=positive_int, default=1, help="Jumlah tebakan teratas per gambar."
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    backend = load_cifar_backend()
    for path in args.images:
        print(format_prediction(path, classify_file(backend, path), args.top))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

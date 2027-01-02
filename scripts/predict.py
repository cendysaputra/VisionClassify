"""Classify image files from the command line with the app's models.

    python scripts/predict.py photo.jpg other.png
    python scripts/predict.py --mode umum --top 5 photo.jpg
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, TypedDict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from classify import ImageLoadError, Prediction, load_cifar_backend, load_image

if TYPE_CHECKING:
    from collections.abc import Sequence

    from PIL import Image


class Backend(Protocol):
    """What both classify.CifarBackend and the General backends offer."""

    def predict(self, image: Image.Image) -> Prediction:
        """Classify one image decoded by classify.load_image."""
        ...


def format_prediction(path: Path, prediction: Prediction, top: int = 1) -> str:
    """Label, probability and an unsure note, then the next guesses when top > 1."""
    line = f"{path}: {prediction.label} ({prediction.confidence:.2%})"
    if prediction.low_confidence:
        line += " [tidak yakin]"
    for rank, item in enumerate(prediction.ranking[1:top], start=2):
        line += f"\n  {rank}. {item.label} ({item.probability:.2%})"
    return line


class RankedRecord(TypedDict):
    """One entry of a --json record's "top" list."""

    label: str
    probability: float


class PredictionRecord(TypedDict):
    """One --json entry; the keys are what scripts reading the output rely on."""

    file: str
    label: str
    probability: float
    low_confidence: bool
    top: list[RankedRecord]


def prediction_record(path: Path, prediction: Prediction, top: int = 1) -> PredictionRecord:
    """JSON-ready record with the same fields the app shows."""
    return {
        "file": str(path),
        "label": prediction.label,
        "probability": round(prediction.confidence, 6),
        "low_confidence": prediction.low_confidence,
        "top": [
            {"label": item.label, "probability": round(item.probability, 6)}
            for item in prediction.ranking[:top]
        ],
    }


def positive_int(text: str) -> int:
    """argparse type for --top: a whole number of at least 1."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("harus 1 atau lebih")
    return value


# Same extensions as the app's uploader.
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp")


def _is_listed_image(path: Path) -> bool:
    # Hidden files are skipped: macOS leaves "._photo.jpg" metadata files next to every
    # photo on shared drives, and they are not images, so each one was reported as a
    # failure and set exit code 1 for a folder of good photos.
    return path.is_file() and not path.name.startswith(".") and path.suffix.lower() in IMAGE_SUFFIXES


def expand_paths(paths: Sequence[Path]) -> list[Path]:
    """Files as given; folders become their visible image files (not recursive), sorted by name."""
    expanded: list[Path] = []
    for path in paths:
        if path.is_dir():
            expanded.extend(sorted(child for child in path.iterdir() if _is_listed_image(child)))
        else:
            expanded.append(path)
    return expanded


def classify_file(backend: Backend, path: Path) -> Prediction:
    """Decode a file exactly as the app decodes an upload, then predict."""
    # Pillow reads from the open file, so a huge file given by mistake (a video renamed
    # .jpg) is refused from its header instead of first being read into memory whole.
    with path.open("rb") as handle:
        return backend.predict(load_image(handle))


def load_backend(mode: str) -> Backend:
    """CIFAR-10 uses the bundled ONNX file; Umum downloads CLIP once, like the app."""
    if mode == "umum":
        import general

        return general.load_backend()
    return load_cifar_backend()


def build_parser() -> argparse.ArgumentParser:
    """Command line options; help texts are Indonesian like the app."""
    parser = argparse.ArgumentParser(description="Klasifikasikan berkas gambar dari terminal.")
    parser.add_argument(
        "images", nargs="+", type=Path, help="Berkas JPG, PNG, atau WEBP, atau folder berisi gambar."
    )
    parser.add_argument(
        "--top", type=positive_int, default=1, help="Jumlah tebakan teratas per gambar."
    )
    parser.add_argument("--json", action="store_true", help="Cetak hasil sebagai JSON.")
    parser.add_argument(
        "--mode",
        choices=("cifar", "umum"),
        default="cifar",
        help="cifar: 10 kelas CIFAR-10 (bawaan). umum: ratusan label sehari-hari.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Classify every given file; exit status 2 if the model failed to load, 1 if any file could not be read, else 0."""
    parser = build_parser()
    args = parser.parse_args(argv)
    paths = expand_paths(args.images)
    if not paths:
        # Checked before loading a model, which can mean a 307 MB download in umum mode.
        parser.error("tidak ada berkas JPG, PNG, atau WEBP yang ditemukan")
    try:
        backend = load_backend(args.mode)
    except FileNotFoundError as exc:
        # load_cifar_backend raises it with the missing model path as its only argument.
        print(f"Berkas model tidak ditemukan: {exc}", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        # general.GeneralModelError (no connection, a broken download, a missing label
        # file) carries an Indonesian message; print it instead of a traceback.
        print(f"Model tidak dapat dimuat: {exc}", file=sys.stderr)
        return 2
    records: list[PredictionRecord] = []
    failed = 0
    for path in paths:
        try:
            prediction = classify_file(backend, path)
        except (OSError, ImageLoadError) as exc:
            # Keep going so one bad file in a folder does not hide the other results.
            failed += 1
            reason = exc.strerror if isinstance(exc, OSError) and exc.strerror else str(exc)
            print(f"{path}: {reason}", file=sys.stderr)
            continue
        if args.json:
            records.append(prediction_record(path, prediction, args.top))
        else:
            print(format_prediction(path, prediction, args.top))
    if args.json:
        print(json.dumps(records, ensure_ascii=False, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

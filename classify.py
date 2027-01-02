"""Image decoding for both modes, and the CIFAR-10 ONNX classifier.

load_image() is the one place uploads are decoded, by the app and by scripts/predict.py,
so both modes get the same size limits and orientation handling.
"""

from __future__ import annotations

import io
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Protocol

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

if TYPE_CHECKING:
    from collections.abc import Sequence

CLASS_NAMES: tuple[str, ...] = (
    "Airplane",
    "Automobile",
    "Bird",
    "Cat",
    "Deer",
    "Dog",
    "Frog",
    "Horse",
    "Ship",
    "Truck",
)

MODEL_FILENAME = "model_vit_cifar10.onnx"
MODEL_INPUT_SIZE = 224
PREVIEW_MAX_SIDE = 512
# Longest side kept after decoding. Must stay at least PREVIEW_MAX_SIDE and
# general._MAX_SIDE (768), the largest sizes used after loading.
DECODE_MAX_SIDE = 1024
# Images with more pixels are refused from their header, before decoding (see load_image).
MAX_IMAGE_PIXELS = 40_000_000
ALLOWED_FORMATS = ("JPEG", "PNG", "WEBP")
LOW_CONFIDENCE_THRESHOLD = 0.5
TTA_POLICIES: dict[str, tuple[bool, ...]] = {
    "single": (False,),
    "flip": (False, True),
}
# The policy the app uses. Changing it changes the measured accuracy, so it is only
# changed together with a Verify model accuracy run (AGENTS.md rules 7 and 8).
TTA_POLICY = "single"

_UNREADABLE = "Gambar tidak dapat dibaca. Gunakan file JPG, PNG, atau WEBP yang valid."


class ImageLoadError(ValueError):
    """An upload that cannot be used; the Indonesian message is shown to the user."""


class _NodeArg(Protocol):
    @property
    def name(self) -> str: ...


class OnnxSession(Protocol):
    """The part of onnxruntime.InferenceSession the backends use.

    Typing against this instead of object lets mypy check the calls, and lets
    tests pass a small fake without importing onnxruntime.
    """

    def get_inputs(self) -> Sequence[_NodeArg]: ...

    def get_outputs(self) -> Sequence[_NodeArg]: ...

    def run(self, output_names: list[str] | None, input_feed: dict[str, np.ndarray]) -> Sequence[Any]: ...


@dataclass(frozen=True)
class RankedClass:
    """One label with its probability, as shown in a result bar."""

    label: str
    probability: float


@dataclass(frozen=True)
class Prediction:
    """A result for one image, shared by both modes and scripts/predict.py.

    `label` and `confidence` repeat the first entry of `ranking`, which holds every label
    in descending probability. `low_confidence` is each mode's own "unsure" rule.
    """

    label: str
    confidence: float
    low_confidence: bool
    ranking: tuple[RankedClass, ...]


def model_path(base_dir: Path | None = None) -> Path:
    """The CIFAR-10 ONNX file, next to this module unless base_dir is given."""
    root = Path(__file__).resolve().parent if base_dir is None else Path(base_dir)
    return root / MODEL_FILENAME


def _to_8bit(image: Image.Image) -> Image.Image:
    """Return a detached 8-bit copy; 16/32-bit grey turns almost white in convert("RGB")."""
    if image.mode not in ("I", "I;16", "I;16L", "I;16B", "I;16N", "F"):
        return image.copy()
    values = np.asarray(image, dtype=np.float32)
    peak = float(values.max()) if values.size else 0.0
    if peak > 255:
        # 16-bit files use the full 0..65535 range; scale anything larger by its peak.
        values = values * (255.0 / max(65535.0, peak))
    grey = Image.fromarray(np.clip(values, 0, 255).astype(np.uint8), "L")
    grey.info = dict(image.info)
    return grey


def _reduced(image: Image.Image) -> Image.Image:
    """Shrink a large decoded PNG/WEBP by a whole factor before any copy is made.

    PNG and WEBP have no draft mode, so a 40 MP file is decoded at full size (about 160 MB
    for RGBA). Copying that full-size image again in _to_8bit doubled the peak, which a few
    uploads at once could push past Streamlit Cloud's 1 GB. reduce() returns a small image
    straight from the decoded one.
    """
    factor = max(image.size) // DECODE_MAX_SIDE
    if factor < 2 or image.mode not in ("L", "LA", "RGB", "RGBA", "RGBX", "CMYK", "I", "F"):
        return image
    try:
        small = image.reduce(factor)
    except ValueError:
        return image
    small.info = dict(image.info)
    return small


def load_image(source: bytes | bytearray | IO[bytes]) -> Image.Image:
    """Decode an upload to an upright 8-bit RGB image of at most DECODE_MAX_SIDE px.

    Only JPEG, PNG and WEBP are opened, images over MAX_IMAGE_PIXELS are refused from the
    header before decoding, and every failure becomes ImageLoadError.
    """
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    if hasattr(source, "seek"):
        source.seek(0)

    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        # Only the formats the uploader accepts, so a renamed PSD/FITS/etc. never
        # reaches a decoder the app does not need.
        with Image.open(source, formats=ALLOWED_FORMATS) as opened:
            # Pillow only raises DecompressionBombError above twice its limit and
            # merely warns in between, so a 70 MP PNG would still be decoded at full
            # size. The header already gives the size; refuse before decoding.
            width, height = opened.size
            if width * height > MAX_IMAGE_PIXELS:
                raise ImageLoadError(_UNREADABLE)
            # A 3 MB JPEG can hold 40 MP; decoding it at full size and copying it
            # three times took about 450 MB, close to Streamlit Cloud's 1 GB with the
            # General model loaded. JPEG can decode at 1/2 to 1/8 scale directly.
            opened.draft("RGB", (DECODE_MAX_SIDE, DECODE_MAX_SIDE))
            opened.load()
            image = _to_8bit(_reduced(opened))
            image.thumbnail((DECODE_MAX_SIDE, DECODE_MAX_SIDE), Image.Resampling.BICUBIC)
            ImageOps.exif_transpose(image, in_place=True)
            image = image.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError) as exc:
        raise ImageLoadError(_UNREADABLE) from exc

    if image.width < 1 or image.height < 1:
        raise ImageLoadError(_UNREADABLE)
    return image


def preview_image(image: Image.Image, max_side: int = PREVIEW_MAX_SIDE) -> Image.Image:
    """Copy shrunk to at most max_side px for display; the model input is made separately."""
    preview = image.copy()
    preview.thumbnail((max_side, max_side))
    return preview


def center_square(image: Image.Image) -> Image.Image:
    """Largest centred square, as a detached copy.

    CIFAR-10 images are square, so the model only sees the middle of a wide photo; the
    app tells users to keep the object centred for that reason.
    """
    width, height = image.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    # Detach cropped pixels
    return image.crop((left, top, left + side, top + side)).copy()


def preprocess(image: Image.Image) -> np.ndarray:
    """(1, 3, 224, 224) float32 batch in [-1, 1], the input the CIFAR-10 model was trained on.

    Large crops are first shrunk to PREVIEW_MAX_SIDE with bilinear filtering, then to
    224 px, matching scripts/eval_cifar_test.py so measured accuracy is the app's.
    """
    if image.mode != "RGB":
        image = image.convert("RGB")
    prepared = center_square(image)
    if max(prepared.size) > PREVIEW_MAX_SIDE:
        prepared.thumbnail((PREVIEW_MAX_SIDE, PREVIEW_MAX_SIDE), Image.Resampling.BILINEAR)
    resized = prepared.resize((MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), Image.Resampling.BILINEAR)
    array = (np.asarray(resized, dtype=np.float32) / 255.0 - 0.5) / 0.5
    if array.shape != (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE, 3):
        raise ImageLoadError("Gambar tidak dapat diubah ke ukuran masukan model.")
    nchw = np.transpose(array, (2, 0, 1))
    return np.ascontiguousarray(nchw[np.newaxis, ...], dtype=np.float32)


def horizontal_flip(batch: np.ndarray) -> np.ndarray:
    """Mirror an (N, C, H, W) batch left to right, the view the flip policy adds."""
    array = np.asarray(batch)
    if array.ndim != 4:
        raise ValueError("Batch cermin harus berbentuk (N, kanal, tinggi, lebar).")
    return np.ascontiguousarray(np.flip(array, axis=3))


def tta_views(batch: np.ndarray, policy: str = TTA_POLICY) -> np.ndarray:
    """Stack the batch once per view of `policy`; predict averages their probabilities."""
    if policy not in TTA_POLICIES:
        raise ValueError(f"Kebijakan TTA tidak dikenal: {policy!r}")
    views = [horizontal_flip(batch) if flip else np.asarray(batch) for flip in TTA_POLICIES[policy]]
    return np.concatenate(views, axis=0)


def softmax(logits: np.ndarray) -> np.ndarray:
    """Softmax over the last axis, shifted by the max so large logits do not overflow.

    Non-finite logits are refused instead of turning into NaN probabilities on screen.
    """
    values = np.asarray(logits, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("Model mengembalikan nilai yang tidak valid.")
    shifted = values - np.max(values, axis=-1, keepdims=True)
    exponents = np.exp(shifted)
    probabilities: np.ndarray = exponents / np.sum(exponents, axis=-1, keepdims=True)
    return probabilities


def average_probabilities(views: np.ndarray) -> np.ndarray:
    """Mean probability per class over the TTA views of one image, shape (views, 10)."""
    rows = np.asarray(views, dtype=np.float64)
    if rows.ndim != 2 or rows.shape[0] < 1 or rows.shape[1] != len(CLASS_NAMES):
        raise ValueError(
            f"Rata-rata membutuhkan bentuk (tampilan, {len(CLASS_NAMES)}), "
            f"diterima {tuple(np.asarray(views).shape)}."
        )
    if not np.all(np.isfinite(rows)):
        raise ValueError("Probabilitas berisi nilai yang tidak valid.")
    averaged: np.ndarray = rows.mean(axis=0)
    return averaged


def class_probabilities(output: np.ndarray) -> np.ndarray:
    """Check a model output is 10 finite probabilities, as (10,) or (1, 10), and flatten it."""
    probs = np.asarray(output, dtype=np.float64)
    expected = (len(CLASS_NAMES),)
    if probs.shape == (1, len(CLASS_NAMES)):
        probs = probs[0]
    if probs.shape != expected:
        raise ValueError(
            f"Model mengembalikan bentuk {tuple(np.asarray(output).shape)}, "
            f"diharapkan {expected} atau (1, {len(CLASS_NAMES)})."
        )
    if not np.all(np.isfinite(probs)):
        raise ValueError("Model mengembalikan nilai yang tidak valid.")
    return probs


def top_indices(probabilities: np.ndarray, k: int = 3) -> list[int]:
    """Indices of the k largest probabilities, largest first; empty for k <= 0."""
    probs = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if probs.size == 0 or k <= 0:
        return []
    order = np.argsort(probs)[::-1]
    return [int(index) for index in order[: min(k, probs.size)]]


def summarize_prediction(output: np.ndarray) -> Prediction:
    """Full ranking of the 10 classes, with low_confidence below LOW_CONFIDENCE_THRESHOLD."""
    probs = class_probabilities(output)
    ranking = tuple(
        RankedClass(CLASS_NAMES[index], float(probs[index]))
        for index in top_indices(probs, len(CLASS_NAMES))
    )
    top = ranking[0]
    return Prediction(
        label=top.label,
        confidence=top.probability,
        low_confidence=top.probability < LOW_CONFIDENCE_THRESHOLD,
        ranking=ranking,
    )


class CifarBackend:
    """The CIFAR-10 ONNX session; one instance is shared by every visitor of the server.

    The lock serialises session.run, the same way general.GeneralBackend does.
    """

    def __init__(self, session: OnnxSession):
        self._session = session
        self._lock = threading.Lock()
        self._input_name = session.get_inputs()[0].name
        self._output_name = session.get_outputs()[0].name

    def predict_logits(self, batch: np.ndarray) -> np.ndarray:
        """Raw model outputs for an (N, 3, 224, 224) batch; evaluation uses this directly."""
        with self._lock:
            output = self._session.run([self._output_name], {self._input_name: batch})[0]
        return np.asarray(output, dtype=np.float32)

    def predict(self, image: Image.Image, policy: str = TTA_POLICY) -> Prediction:
        """Classify one decoded image with the app's preprocessing and test-time policy."""
        batch = preprocess(image)
        logits = self.predict_logits(tta_views(batch, policy))
        probs = softmax(logits)
        return summarize_prediction(average_probabilities(probs))


def load_cifar_backend(path: Path | None = None) -> CifarBackend:
    """Open the CIFAR-10 model on the CPU with at most 4 intra-op threads.

    Raises FileNotFoundError before importing onnxruntime when the file is missing, so
    the app can show which file to put back.
    """
    source = model_path() if path is None else Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = min(4, os.cpu_count() or 1)
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(source),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    return CifarBackend(session)

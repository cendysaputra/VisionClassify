"""General mode: zero-shot labels for everyday photos with CLIP ViT-L/14.

The image encoder (INT8 ONNX, 307 MB) is downloaded once and checked by SHA-256; the
256 labels are precomputed text embeddings in data/general_label_embeddings.npz, built
by scripts/build_general_embeddings.py. A photo gets the label whose prompt is closest,
and is marked unsure when it is barely closer to a label than to the null prompts.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

from classify import OnnxSession, Prediction, RankedClass
from general_labels import LABELS, NULL_PROMPTS, label_by_id

VISION_FILENAME = "clip-vit-l14-vision-int8.onnx"
VISION_URL = (
    "https://huggingface.co/Xenova/clip-vit-large-patch14/resolve/"
    "c307790166907339eed5a9a53a249af534102536/onnx/vision_model_quantized.onnx"
)
VISION_SHA256 = "9a658de8944a2001719beabf6c5030cfe7b3dc80e85983f69fc648d6b4d7ec0f"
VISION_BYTES = 307_001_500
EMBEDDINGS_FILENAME = "general_label_embeddings.npz"
EMBED_DIM = 768
BACKEND_ID = "clip-vit-l14-int8-9a658de8"
LOGIT_SCALE = 100.0
# CLIP ViT-L/14 cosine scores sit in a narrower range than ViT-B/16, so near-synonym
# labels (e.g. house vs cottage) are closer even on sharp photos; NULL_MARGIN still
# flags noise and abstract uploads as low-confidence.
NULL_MARGIN = 0.022
MIN_LABEL_GAP = 0.003
INPUT_SIZE = 224
_MAX_SIDE = 768
_MAX_ASPECT = 3
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
_DOWNLOAD_CHUNK = 1024 * 1024


class GeneralModelError(RuntimeError):
    """A General mode failure; the message is Indonesian and shown to the user as is."""


def embeddings_path() -> Path:
    """The committed label pack, data/general_label_embeddings.npz."""
    return Path(__file__).resolve().parent / "data" / EMBEDDINGS_FILENAME


def cache_dir() -> Path:
    """Where the CLIP weights are kept: $GENERAL_MODEL_CACHE, else ~/.cache/VisionClassify."""
    override = os.environ.get("GENERAL_MODEL_CACHE")
    if override:
        # A value set outside a shell (a hosting dashboard, a .env file) keeps "~" literally.
        return Path(override).expanduser()
    return Path.home() / ".cache" / "VisionClassify"


def vision_model_path() -> Path:
    return cache_dir() / VISION_FILENAME


def vision_weights_cached() -> bool:
    """Whether a file of the right size is cached; only picks the spinner text, not a hash check."""
    path = vision_model_path()
    return path.is_file() and path.stat().st_size == VISION_BYTES


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_DOWNLOAD_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, dest: Path, max_bytes: int = VISION_BYTES) -> None:
    """Stream url to dest in 1 MB chunks; any failure deletes dest and raises GeneralModelError."""
    request = urllib.request.Request(url, headers={"User-Agent": "VisionClassify/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, dest.open("wb") as handle:
            written = 0
            while True:
                chunk = response.read(_DOWNLOAD_CHUNK)
                if not chunk:
                    break
                written += len(chunk)
                # The expected size is known, so a wrong or endless response is cut
                # off here instead of filling the disk before the hash check runs.
                if written > max_bytes:
                    raise GeneralModelError(
                        "Berkas model umum tidak utuh. Muat ulang halaman untuk mengunduh lagi."
                    )
                handle.write(chunk)
    except GeneralModelError:
        dest.unlink(missing_ok=True)
        raise
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        dest.unlink(missing_ok=True)
        raise GeneralModelError(
            "Model umum tidak dapat diunduh. Periksa koneksi, lalu muat ulang halaman."
        ) from exc


def _marker(path: Path) -> Path:
    """The file that remembers a passed hash check, next to the weights."""
    return path.with_name(f"{path.name}.verified")


def _stamp(path: Path) -> str:
    """Size, modification time and expected hash; any change to the file changes the stamp."""
    info = path.stat()
    return f"{info.st_size} {info.st_mtime_ns} {VISION_SHA256}"


def _recently_verified(path: Path) -> bool:
    """True when this exact file (same size and modification time) already passed the hash check.

    Hashing the 307 MB file takes seconds of CPU; without this it ran again every time the
    cached backend was released and loaded again.
    """
    try:
        return _marker(path).read_text(encoding="ascii") == _stamp(path)
    except OSError:
        return False


def _remember_verified(path: Path) -> None:
    # Only a speed-up; a read-only cache folder still works, it just hashes again next time.
    with contextlib.suppress(OSError):
        _marker(path).write_text(_stamp(path), encoding="ascii")


def ensure_vision_model() -> Path:
    """Path of verified CLIP weights, downloading them first when missing or wrong.

    The download goes to a per-process .part file and only replaces the cached file after
    its SHA-256 matches, so a cut connection or a second server process never leaves a
    half-written model where the app would load it.
    """
    path = vision_model_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and _recently_verified(path):
        return path
    if path.is_file() and _file_sha256(path) == VISION_SHA256:
        _remember_verified(path)
        return path
    temporary = path.with_name(f"{path.name}.{os.getpid()}.part")
    try:
        _download(VISION_URL, temporary)
        if _file_sha256(temporary) != VISION_SHA256:
            raise GeneralModelError(
                "Berkas model umum tidak utuh. Muat ulang halaman untuk mengunduh lagi."
            )
        temporary.replace(path)
        _remember_verified(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def _unit_rows(vectors: np.ndarray) -> np.ndarray:
    """L2-normalised copy, one row per vector, so a dot product is the cosine similarity."""
    rows = np.array(vectors, dtype=np.float32, copy=True)
    if rows.ndim == 1:
        rows = rows.reshape(1, -1)
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    np.maximum(norms, 1e-12, out=norms)
    rows /= norms
    return rows


def _softmax(scores: np.ndarray) -> np.ndarray:
    """Label probabilities from cosine scores, scaled by CLIP's LOGIT_SCALE like the original model."""
    logits = LOGIT_SCALE * np.asarray(scores, dtype=np.float64)
    logits -= np.max(logits)
    exponents = np.exp(logits)
    total = float(exponents.sum())
    if not np.isfinite(total) or total <= 0:
        raise GeneralModelError("Skor label tidak valid.")
    return exponents / total


def score_embeddings(
    image_embed: np.ndarray,
    prompt_embeds: np.ndarray,
    prompt_label_index: np.ndarray,
    null_embeds: np.ndarray,
) -> Prediction:
    """Rank all labels for one image embedding by cosine similarity.

    A label's score is the best of its prompt rows. The result is unsure when the best
    label beats the null prompts by less than NULL_MARGIN, or the runner-up by less than
    MIN_LABEL_GAP.
    """
    image = _unit_rows(np.asarray(image_embed, dtype=np.float32).reshape(-1))[0]
    prompts = _unit_rows(prompt_embeds)
    nulls = _unit_rows(null_embeds)
    index = np.asarray(prompt_label_index, dtype=np.int32).reshape(-1)
    if prompts.ndim != 2 or prompts.shape[0] != index.shape[0] or prompts.shape[1] != image.shape[0]:
        raise GeneralModelError("Bentuk embedding label tidak sesuai.")
    if nulls.ndim != 2 or nulls.shape[1] != image.shape[0] or nulls.shape[0] == 0:
        raise GeneralModelError("Embedding pembanding tidak sesuai.")
    similarities = prompts @ image
    if not np.all(np.isfinite(similarities)):
        raise GeneralModelError("Embedding gambar tidak valid.")
    label_scores = np.full(len(LABELS), -np.inf, dtype=np.float32)
    np.maximum.at(label_scores, index, similarities)
    if not np.all(np.isfinite(label_scores)):
        raise GeneralModelError("Embedding label tidak lengkap.")
    null_score = float(np.max(nulls @ image))
    order = np.argsort(-label_scores)
    best = float(label_scores[order[0]])
    second = float(label_scores[order[1]]) if order.size > 1 else best
    probabilities = _softmax(label_scores)
    ranking = tuple(
        RankedClass(LABELS[int(item)].name_id, float(probabilities[int(item)]))
        for item in order
    )
    low_confidence = (best - null_score) < NULL_MARGIN or (best - second) < MIN_LABEL_GAP
    top = ranking[0]
    return Prediction(
        label=top.label,
        confidence=top.probability,
        low_confidence=low_confidence,
        ranking=ranking,
    )


def _limit_aspect(image: Image.Image, max_ratio: int) -> Image.Image:
    """Centre crop a very wide or tall image to at most max_ratio:1, keeping its middle."""
    width, height = image.size
    if width > height * max_ratio:
        new_width = height * max_ratio
        left = (width - new_width) // 2
        return image.crop((left, 0, left + new_width, height))
    if height > width * max_ratio:
        new_height = width * max_ratio
        top = (height - new_height) // 2
        return image.crop((0, top, width, top + new_height))
    return image


def preprocess_general(image: Image.Image) -> np.ndarray:
    """CLIP input batch: shortest side to 224 px, centre crop, CLIP mean/std, NCHW.

    Very wide or tall photos are first cropped to at most a 3:1 ratio, so the centre crop
    still shows a meaningful part of them.
    """
    prepared = image.convert("RGB")
    prepared.thumbnail((_MAX_SIDE, _MAX_SIDE), Image.Resampling.BICUBIC)
    prepared = _limit_aspect(prepared, _MAX_ASPECT)
    width, height = prepared.size
    if width < 1 or height < 1:
        raise GeneralModelError("Gambar terlalu kecil untuk mode Umum.")
    if width < height:
        new_width = INPUT_SIZE
        new_height = max(INPUT_SIZE, round(height * INPUT_SIZE / width))
    else:
        new_height = INPUT_SIZE
        new_width = max(INPUT_SIZE, round(width * INPUT_SIZE / height))
    resized = prepared.resize((new_width, new_height), Image.Resampling.BICUBIC)
    left = max(0, (new_width - INPUT_SIZE) // 2)
    top = max(0, (new_height - INPUT_SIZE) // 2)
    cropped = resized.crop((left, top, left + INPUT_SIZE, top + INPUT_SIZE))
    if cropped.size != (INPUT_SIZE, INPUT_SIZE):
        cropped = cropped.resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BICUBIC)
    array = np.asarray(cropped, dtype=np.float32) / 255.0
    array = (array - CLIP_MEAN) / CLIP_STD
    array = np.transpose(array, (2, 0, 1))
    return np.ascontiguousarray(array[np.newaxis, ...], dtype=np.float32)


def load_embedding_pack(path: Path | None = None) -> dict[str, np.ndarray]:
    """Read and validate a label pack: every label covered, shapes right, no pickles.

    The pack's label keys must equal general_labels.LABELS in order, so a pack built for
    another label list is refused instead of naming photos with the wrong labels.
    """
    source = embeddings_path() if path is None else Path(path)
    if not source.is_file():
        raise GeneralModelError("Berkas label mode Umum tidak ditemukan.")
    with np.load(source, allow_pickle=False) as data:
        embeddings = np.array(data["embeddings"], dtype=np.float32, copy=True)
        label_index = np.array(data["label_index"], dtype=np.int32, copy=True)
        null_embeddings = np.array(data["null_embeddings"], dtype=np.float32, copy=True)
        keys = tuple(str(item) for item in data["keys"].tolist())
    expected = tuple(label.key for label in LABELS)
    if keys != expected:
        raise GeneralModelError("Berkas label umum tidak cocok dengan daftar label.")
    if embeddings.ndim != 2 or embeddings.shape[1] != EMBED_DIM:
        raise GeneralModelError("Bentuk embedding label tidak sesuai.")
    if label_index.shape != (embeddings.shape[0],):
        raise GeneralModelError("Indeks label tidak sesuai dengan embedding.")
    if label_index.size == 0 or int(label_index.min()) < 0 or int(label_index.max()) >= len(LABELS):
        raise GeneralModelError("Indeks label di luar daftar.")
    if set(label_index.tolist()) != set(range(len(LABELS))):
        raise GeneralModelError("Ada label tanpa embedding.")
    if null_embeddings.shape != (len(NULL_PROMPTS), EMBED_DIM):
        raise GeneralModelError("Embedding pembanding tidak sesuai.")
    return {
        "embeddings": embeddings,
        "label_index": label_index,
        "null_embeddings": null_embeddings,
    }


class GeneralBackend:
    """CLIP image encoder plus the label pack; one instance is shared by all visitors.

    The lock serialises session.run so concurrent visitors do not run the encoder at once.
    """

    def __init__(self, session: OnnxSession, pack: dict[str, np.ndarray], cache_id: str = BACKEND_ID):
        self._session = session
        self._lock = threading.Lock()
        self._input_name = session.get_inputs()[0].name
        self.prompt_embeds = pack["embeddings"]
        self.prompt_labels = pack["label_index"]
        self.null_embeds = pack["null_embeddings"]
        self.cache_id = cache_id

    def embed_batch(self, batch: np.ndarray) -> np.ndarray:
        """Raw image embeddings, one row per image of a preprocess_general batch."""
        try:
            with self._lock:
                output = self._session.run(["image_embeds"], {self._input_name: batch})[0]
        except Exception as exc:
            raise GeneralModelError("Prediksi mode Umum gagal untuk gambar ini.") from exc
        return np.asarray(output, dtype=np.float32).reshape(len(batch), -1)

    def embed_image(self, image: Image.Image) -> np.ndarray:
        """The embedding of one photo, preprocessed exactly as in the app."""
        row: np.ndarray = self.embed_batch(preprocess_general(image))[0]
        return row

    def predict(self, image: Image.Image) -> Prediction:
        """Embed one photo and rank all 256 labels (see score_embeddings)."""
        return score_embeddings(
            self.embed_image(image),
            self.prompt_embeds,
            self.prompt_labels,
            self.null_embeds,
        )


class _FixedBackend:
    """Fixed answer for tests and GENERAL_MODEL_MOCK; never downloads or runs a model."""

    def __init__(self, prediction: Prediction, cache_id: str):
        self._prediction = prediction
        self.cache_id = cache_id

    def predict(self, image: Image.Image) -> Prediction:
        """The fixed answer, whatever the image."""
        return self._prediction


def _mock_backend(kind: str) -> _FixedBackend:
    """'sure' or 'unsure' fixed answers, so app tests cover both result cards."""
    if kind == "unsure":
        ranking = (
            RankedClass("Komputer", 0.08),
            RankedClass("Ladang", 0.05),
            RankedClass("Garpu", 0.04),
            RankedClass("Mouse komputer", 0.02),
            RankedClass("Semut", 0.02),
        )
        return _FixedBackend(Prediction("Komputer", 0.08, low_confidence=True, ranking=ranking), "mock-unsure")
    if kind == "sure":
        ranking = (
            RankedClass("Rumah", 0.53),
            RankedClass("Pondok", 0.18),
            RankedClass("Kabin", 0.04),
            RankedClass("Lumbung", 0.04),
            RankedClass("Desa", 0.02),
        )
        return _FixedBackend(Prediction("Rumah", 0.53, low_confidence=False, ranking=ranking), "mock-sure")
    raise GeneralModelError("Mode uji model umum tidak dikenal.")


def load_backend() -> GeneralBackend | _FixedBackend:
    """The General mode backend, or a fixed one when GENERAL_MODEL_MOCK is set (tests only)."""
    mock = os.environ.get("GENERAL_MODEL_MOCK")
    if mock:
        return _mock_backend(mock)
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise GeneralModelError("Dependensi onnxruntime belum terpasang.") from exc
    # The label pack ships with the app; check it before the 307 MB download, so a broken
    # deploy says so at once instead of after the download.
    pack = load_embedding_pack()
    model_path = ensure_vision_model()
    options = ort.SessionOptions()
    options.intra_op_num_threads = min(4, os.cpu_count() or 1)
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    try:
        session = ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
    except Exception as exc:
        raise GeneralModelError(
            "Model umum tidak dapat dimuat. Muat ulang halaman, lalu coba lagi."
        ) from exc
    return GeneralBackend(session, pack)


def english_name(name_id: str) -> str | None:
    """English name shown under an Indonesian label in the result card, if the label exists."""
    label = label_by_id(name_id)
    if label is None:
        return None
    return label.name_en

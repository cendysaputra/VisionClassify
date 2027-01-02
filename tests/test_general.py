from __future__ import annotations

import io
import sys
import types
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Never

import numpy as np
import pytest
from PIL import Image

import general
from general import (
    MIN_LABEL_GAP,
    NULL_MARGIN,
    GeneralModelError,
    load_embedding_pack,
    preprocess_general,
    score_embeddings,
)
from general_labels import LABELS, NULL_PROMPTS, SPECIAL_PROMPTS, GeneralLabel, label_by_id, prompt_texts

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def _label(key: str) -> GeneralLabel:
    return next(item for item in LABELS if item.key == key)


def test_label_list_covers_everyday_categories() -> None:
    assert 200 <= len(LABELS) <= 400
    keys = [item.key for item in LABELS]
    names = [item.name_id for item in LABELS]
    assert len(keys) == len(set(keys))
    assert len(names) == len(set(names))
    for key in ("person", "man", "woman", "house", "building", "rock", "cat", "car", "pizza"):
        assert key in keys
    categories = {item.category for item in LABELS}
    assert categories == {
        "orang",
        "bangunan",
        "alam",
        "hewan",
        "makanan",
        "kendaraan",
        "benda",
        "pakaian",
        "tempat",
    }
    assert all(prompt_texts(item) for item in LABELS)
    assert set(SPECIAL_PROMPTS) <= set(keys)


def test_person_house_and_rock_prompts_are_explicit() -> None:
    assert "a photo of a human." in prompt_texts(_label("person"))
    assert prompt_texts(_label("house"))[0] == "a photo of a house."
    rock_prompts = prompt_texts(_label("rock"))
    assert "a photo of a rock." in rock_prompts
    assert "a photo of a stone." in rock_prompts
    assert "a photo of a boulder." in rock_prompts
    assert _label("person").name_id == "Orang"
    assert _label("house").name_id == "Rumah"
    assert _label("rock").name_id == "Batu"
    house = label_by_id("Rumah")
    assert house is not None
    assert house.key == "house"


def test_default_prompt_uses_an_article_for_vowels() -> None:
    assert prompt_texts(_label("apple")) == ("a photo of an apple.",)
    assert prompt_texts(_label("car")) == ("a photo of a car.",)


def test_preprocess_is_clip_batch() -> None:
    batch = preprocess_general(Image.new("RGB", (80, 40), (10, 20, 30)))
    assert batch.shape == (1, 3, 224, 224)
    assert batch.dtype == np.float32
    assert batch.flags["C_CONTIGUOUS"]
    assert np.all(np.isfinite(batch))


def test_preprocess_limits_extreme_aspect_ratio() -> None:
    batch = preprocess_general(Image.new("RGB", (4000, 8), (255, 0, 0)))
    assert batch.shape == (1, 3, 224, 224)
    assert np.all(np.isfinite(batch))


def test_saved_pack_matches_the_label_list() -> None:
    pack = load_embedding_pack()
    expected_rows = sum(len(prompt_texts(item)) for item in LABELS)
    assert pack["embeddings"].shape == (expected_rows, general.EMBED_DIM)
    assert pack["null_embeddings"].shape == (len(NULL_PROMPTS), general.EMBED_DIM)
    assert set(np.unique(pack["label_index"])).issuperset(set(range(len(LABELS))))


def test_saved_rock_prompt_predicts_batu() -> None:
    pack = load_embedding_pack()
    rock_index = next(index for index, item in enumerate(LABELS) if item.key == "rock")
    row = int(np.flatnonzero(pack["label_index"] == rock_index)[0])
    prediction = score_embeddings(
        pack["embeddings"][row],
        pack["embeddings"],
        pack["label_index"],
        pack["null_embeddings"],
    )
    assert prediction.label == "Batu"
    assert not prediction.low_confidence
    assert prediction.ranking[0].probability >= prediction.ranking[1].probability
    assert len(prediction.ranking) == len(LABELS)


def test_null_prompt_is_not_sure() -> None:
    pack = load_embedding_pack()
    prediction = score_embeddings(
        pack["null_embeddings"][0],
        pack["embeddings"],
        pack["label_index"],
        pack["null_embeddings"],
    )
    assert prediction.low_confidence


def test_clear_synthetic_match_is_confident() -> None:
    count = len(LABELS)
    width = count + len(NULL_PROMPTS)
    prompts = np.zeros((count, width), dtype=np.float32)
    for index in range(count):
        prompts[index, index] = 1
    nulls = np.zeros((len(NULL_PROMPTS), width), dtype=np.float32)
    for index in range(len(NULL_PROMPTS)):
        nulls[index, count + index] = 1
    prediction = score_embeddings(prompts[0], prompts, np.arange(count), nulls)
    assert prediction.label == LABELS[0].name_id
    assert not prediction.low_confidence
    assert prediction.confidence == pytest.approx(1)


def test_small_gap_is_not_sure() -> None:
    count = len(LABELS)
    width = 16
    rng = np.random.default_rng(0)
    prompts = rng.normal(size=(count, width)).astype(np.float32)
    prompts /= np.linalg.norm(prompts, axis=1, keepdims=True)
    prompts[1] = prompts[0] + 0.001 * prompts[2]
    prompts[1] /= np.linalg.norm(prompts[1])
    nulls = rng.normal(size=(len(NULL_PROMPTS), width)).astype(np.float32)
    for index in range(len(nulls)):
        nulls[index] -= prompts[0] * float(np.dot(nulls[index], prompts[0]))
        nulls[index] /= np.linalg.norm(nulls[index])
    prediction = score_embeddings(prompts[0], prompts, np.arange(count), nulls)
    assert prediction.label == LABELS[0].name_id
    assert prediction.low_confidence
    assert NULL_MARGIN > 0
    assert MIN_LABEL_GAP > 0


def _margin_case(null_similarity: float) -> bool:
    """low_confidence for an image that matches label 0 exactly, with a null prompt at
    the given cosine similarity and every other label far away."""
    count = len(LABELS)
    width = count + 1
    prompts = np.zeros((count, width), dtype=np.float32)
    prompts[0, 0] = 1
    for index in range(1, count):
        prompts[index, index + 1] = 1  # orthogonal to the image: similarity 0
    angle = np.arccos(null_similarity)
    nulls = np.zeros((len(NULL_PROMPTS), width), dtype=np.float64)
    nulls[:, 0] = np.cos(angle)
    nulls[:, 1] = np.sin(angle)
    image = np.zeros(width, dtype=np.float32)
    image[0] = 1
    return score_embeddings(image, prompts, np.arange(count), nulls.astype(np.float32)).low_confidence


def test_null_margin_is_the_exact_boundary_for_unsure() -> None:
    # Best label similarity is 1; unsure when it beats the null prompts by less than NULL_MARGIN.
    assert _margin_case(1.0 - NULL_MARGIN + 0.002)
    assert not _margin_case(1.0 - NULL_MARGIN - 0.002)


def _gap_case(runner_up_similarity: float) -> bool:
    """low_confidence for an image that matches label 0 exactly, label 1 at the given
    similarity, and the null prompts far away."""
    count = len(LABELS)
    width = count + 2
    prompts = np.zeros((count, width), dtype=np.float64)
    prompts[0, 0] = 1
    angle = np.arccos(runner_up_similarity)
    prompts[1, 0] = np.cos(angle)
    prompts[1, 1] = np.sin(angle)
    for index in range(2, count):
        prompts[index, index] = 1
    nulls = np.zeros((len(NULL_PROMPTS), width), dtype=np.float32)
    nulls[:, width - 1] = 1  # orthogonal to the image: similarity 0
    image = np.zeros(width, dtype=np.float32)
    image[0] = 1
    return score_embeddings(image, prompts.astype(np.float32), np.arange(count), nulls).low_confidence


def test_min_label_gap_is_the_exact_boundary_for_unsure() -> None:
    # A near tie with the runner-up is unsure even when the image is far from the null prompts.
    assert _gap_case(1.0 - MIN_LABEL_GAP / 2)
    assert not _gap_case(1.0 - MIN_LABEL_GAP * 2)


def test_a_label_scores_its_best_prompt_row() -> None:
    # Labels with hand-written prompts have several rows; a photo only has to match one.
    count = len(LABELS)
    width = count + 2
    prompts = np.zeros((count + 1, width), dtype=np.float32)
    for index in range(count):
        prompts[index, index + 1] = 1
    prompts[count, 0] = 1  # a second row for label 5, pointing at the image
    label_index = np.concatenate([np.arange(count), [5]])
    nulls = np.zeros((len(NULL_PROMPTS), width), dtype=np.float32)
    nulls[:, width - 1] = 1
    image = np.zeros(width, dtype=np.float32)
    image[0] = 1
    prediction = score_embeddings(image, prompts, label_index, nulls)
    assert prediction.label == LABELS[5].name_id
    assert not prediction.low_confidence


def test_pack_rejects_mismatched_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "bad.npz"
    np.savez(
        path,
        embeddings=np.zeros((1, general.EMBED_DIM), dtype=np.float32),
        label_index=np.zeros(1, dtype=np.int32),
        null_embeddings=np.zeros((len(NULL_PROMPTS), general.EMBED_DIM), dtype=np.float32),
        keys=np.asarray(["bukan-label"]),
    )
    monkeypatch.setattr(general, "embeddings_path", lambda: path)
    with pytest.raises(GeneralModelError):
        load_embedding_pack()


def test_english_name_maps_known_labels_only() -> None:
    assert general.english_name("Rumah") == "house"
    assert general.english_name("Batu") == "rock"
    assert general.english_name("Tidak ada") is None
    assert label_by_id("rumah") is None


def test_mock_backend_is_selected_by_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GENERAL_MODEL_MOCK", "sure")
    backend = general.load_backend()
    prediction = backend.predict(Image.new("RGB", (8, 8)))
    assert backend.cache_id == "mock-sure"
    assert prediction.label == "Rumah"
    assert not prediction.low_confidence

    monkeypatch.setenv("GENERAL_MODEL_MOCK", "lain")
    with pytest.raises(GeneralModelError):
        general.load_backend()


@dataclass
class _Node:
    name: str


class _Session:
    def __init__(self, output: np.ndarray | None = None, error: Exception | None = None):
        self.output = output
        self.error = error
        self.calls: list[tuple[list[str], dict[str, tuple[int, ...]]]] = []

    def get_inputs(self) -> list[_Node]:
        return [_Node("pixel_values")]

    def get_outputs(self) -> list[_Node]:
        return [_Node("image_embeds")]

    def run(self, output_names: list[str] | None, input_feed: dict[str, np.ndarray]) -> list[np.ndarray | None]:
        assert output_names is not None
        self.calls.append((output_names, {key: value.shape for key, value in input_feed.items()}))
        if self.error is not None:
            raise self.error
        return [self.output]


def _pack() -> dict[str, np.ndarray]:
    return load_embedding_pack()


def test_general_backend_feeds_one_clip_batch() -> None:
    pack = _pack()
    rock = int(np.flatnonzero(pack["label_index"] == LABELS.index(_label("rock")))[0])
    session = _Session(output=pack["embeddings"][rock][np.newaxis, :])
    backend = general.GeneralBackend(session, pack)
    prediction = backend.predict(Image.new("RGB", (300, 200), (120, 110, 100)))
    assert session.calls == [(["image_embeds"], {"pixel_values": (1, 3, 224, 224)})]
    assert prediction.label == "Batu"
    assert backend.cache_id == general.BACKEND_ID


def test_general_backend_reports_runtime_errors_in_indonesian() -> None:
    backend = general.GeneralBackend(_Session(error=RuntimeError("onnx")), _pack())
    with pytest.raises(GeneralModelError, match="Prediksi mode Umum gagal"):
        backend.predict(Image.new("RGB", (64, 64)))


def test_embed_batch_returns_one_row_per_image() -> None:
    rows = np.arange(2 * general.EMBED_DIM, dtype=np.float32).reshape(2, 1, general.EMBED_DIM)
    session = _Session(output=rows)
    backend = general.GeneralBackend(session, _pack())
    batch = np.zeros((2, 3, general.INPUT_SIZE, general.INPUT_SIZE), dtype=np.float32)
    embeds = backend.embed_batch(batch)
    assert embeds.shape == (2, general.EMBED_DIM)
    np.testing.assert_array_equal(embeds[1], rows[1, 0])


class _FakeResponse(io.BytesIO):
    """Stands in for urlopen's response; BytesIO already works as a context manager."""


def test_download_stops_when_the_response_is_larger_than_expected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(general, "_DOWNLOAD_CHUNK", 4)
    monkeypatch.setattr(general.urllib.request, "urlopen", lambda *a, **k: _FakeResponse(b"x" * 20))
    dest = tmp_path / "model.part"
    with pytest.raises(general.GeneralModelError):
        general._download("https://example.invalid/model", dest, max_bytes=10)
    assert not dest.exists()


def test_download_writes_a_response_of_the_expected_size(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(general.urllib.request, "urlopen", lambda *a, **k: _FakeResponse(b"x" * 10))
    dest = tmp_path / "model.part"
    general._download("https://example.invalid/model", dest, max_bytes=10)
    assert dest.read_bytes() == b"x" * 10


def _fake_weights(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, payload: bytes = b"weights") -> None:
    import hashlib

    monkeypatch.setenv("GENERAL_MODEL_CACHE", str(tmp_path))
    monkeypatch.setattr(general, "VISION_SHA256", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(general, "VISION_BYTES", len(payload))


def test_ensure_vision_model_reuses_a_verified_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_weights(monkeypatch, tmp_path)
    (tmp_path / general.VISION_FILENAME).write_bytes(b"weights")

    def no_download(*args: object, **kwargs: object) -> Never:
        raise AssertionError("a verified cache must not be downloaded again")

    monkeypatch.setattr(general, "_download", no_download)
    assert general.ensure_vision_model() == tmp_path / general.VISION_FILENAME


def test_ensure_vision_model_hashes_a_verified_file_only_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_weights(monkeypatch, tmp_path)
    (tmp_path / general.VISION_FILENAME).write_bytes(b"weights")
    hashed: list[Path] = []
    real = general._file_sha256

    def counting(path: Path) -> str:
        hashed.append(path)
        return real(path)

    monkeypatch.setattr(general, "_file_sha256", counting)
    general.ensure_vision_model()
    general.ensure_vision_model()
    assert len(hashed) == 1


def test_ensure_vision_model_works_when_the_marker_cannot_be_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_weights(monkeypatch, tmp_path)
    weights = tmp_path / general.VISION_FILENAME
    weights.write_bytes(b"weights")
    # A directory where the marker file should go makes writing it fail, as a
    # read-only cache folder would. The marker only saves time, so loading goes on.
    (tmp_path / f"{general.VISION_FILENAME}.verified").mkdir()
    assert general.ensure_vision_model() == weights
    assert not general._recently_verified(weights)


def test_ensure_vision_model_hashes_again_when_the_file_changed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_weights(monkeypatch, tmp_path)
    path = tmp_path / general.VISION_FILENAME
    path.write_bytes(b"weights")
    general.ensure_vision_model()
    path.write_bytes(b"corrupt")
    monkeypatch.setattr(general, "_download", lambda url, dest: dest.write_bytes(b"weights"))
    assert general.ensure_vision_model().read_bytes() == b"weights"


def test_ensure_vision_model_moves_a_good_download_into_place(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_weights(monkeypatch, tmp_path)
    monkeypatch.setattr(general, "_download", lambda url, dest: dest.write_bytes(b"weights"))
    path = general.ensure_vision_model()
    assert path.read_bytes() == b"weights"
    assert list(tmp_path.glob("*.part")) == []


def test_ensure_vision_model_rejects_a_download_with_the_wrong_hash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_weights(monkeypatch, tmp_path)
    monkeypatch.setattr(general, "_download", lambda url, dest: dest.write_bytes(b"tampered"))
    with pytest.raises(general.GeneralModelError):
        general.ensure_vision_model()
    assert list(tmp_path.iterdir()) == []


def test_ensure_vision_model_replaces_a_corrupt_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_weights(monkeypatch, tmp_path)
    (tmp_path / general.VISION_FILENAME).write_bytes(b"corrupt")
    monkeypatch.setattr(general, "_download", lambda url, dest: dest.write_bytes(b"weights"))
    assert general.ensure_vision_model().read_bytes() == b"weights"


def _write_pack(path: Path, **overrides: np.ndarray) -> Path:
    real = load_embedding_pack()
    arrays = {
        "embeddings": real["embeddings"],
        "label_index": real["label_index"],
        "null_embeddings": real["null_embeddings"],
        "keys": np.asarray([label.key for label in LABELS]),
    }
    arrays.update(overrides)
    # Object arrays on purpose: some tests check that the loader refuses them.
    np.savez(path, allow_pickle=True, **arrays)
    return path


def test_load_embedding_pack_reports_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(GeneralModelError):
        load_embedding_pack(tmp_path / "tidak-ada.npz")


def test_load_embedding_pack_accepts_a_copy_of_the_committed_pack(tmp_path: Path) -> None:
    pack = load_embedding_pack(_write_pack(tmp_path / "pack.npz"))
    assert pack["embeddings"].shape[1] == general.EMBED_DIM


def test_load_embedding_pack_requires_every_label_to_have_a_prompt(tmp_path: Path) -> None:
    real = load_embedding_pack()
    keep = real["label_index"] != 0
    path = _write_pack(
        tmp_path / "pack.npz",
        embeddings=real["embeddings"][keep],
        label_index=real["label_index"][keep],
    )
    with pytest.raises(GeneralModelError):
        load_embedding_pack(path)


def test_load_embedding_pack_checks_the_null_prompt_shape(tmp_path: Path) -> None:
    path = _write_pack(
        tmp_path / "pack.npz",
        null_embeddings=np.zeros((1, general.EMBED_DIM), dtype=np.float32),
    )
    with pytest.raises(GeneralModelError):
        load_embedding_pack(path)


def test_load_embedding_pack_never_unpickles_objects(tmp_path: Path) -> None:
    # np.load runs with allow_pickle=False, so an object array (which would be
    # unpickled, and could run code) is refused instead of loaded.
    path = _write_pack(tmp_path / "pack.npz", keys=np.asarray([object()], dtype=object))
    with pytest.raises(ValueError, match="allow_pickle"):
        load_embedding_pack(path)


@pytest.mark.parametrize(
    ("size", "expected"),
    [((900, 100), (300, 100)), ((100, 900), (100, 300)), ((300, 100), (300, 100)), ((50, 50), (50, 50))],
)
def test_limit_aspect_crops_only_beyond_the_ratio(size: tuple[int, int], expected: tuple[int, int]) -> None:
    image = Image.new("RGB", size)
    assert general._limit_aspect(image, 3).size == expected


def test_limit_aspect_keeps_the_center_of_a_panorama() -> None:
    image = Image.new("RGB", (900, 100), "black")
    image.paste(Image.new("RGB", (300, 100), "white"), (300, 0))
    cropped = general._limit_aspect(image, 3)
    assert cropped.getextrema() == ((255, 255), (255, 255), (255, 255))


def test_cache_dir_follows_the_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GENERAL_MODEL_CACHE", str(tmp_path))
    assert general.cache_dir() == tmp_path
    assert general.vision_model_path() == tmp_path / general.VISION_FILENAME
    monkeypatch.delenv("GENERAL_MODEL_CACHE")
    assert general.cache_dir().name == "VisionClassify"


def test_cache_dir_expands_a_literal_home_tilde(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("GENERAL_MODEL_CACHE", "~/model-cache")
    assert general.cache_dir() == tmp_path / "model-cache"


def test_vision_weights_cached_needs_a_file_of_the_full_size(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The app picks "loading" or "downloading 307 MB" from this; a partial file from an
    # interrupted download must still say downloading.
    _fake_weights(monkeypatch, tmp_path, payload=b"weights")
    weights = tmp_path / general.VISION_FILENAME
    assert not general.vision_weights_cached()
    weights.write_bytes(b"weig")
    assert not general.vision_weights_cached()
    weights.write_bytes(b"weights")
    assert general.vision_weights_cached()


def test_download_failure_removes_the_partial_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class _BrokenResponse(_FakeResponse):
        def read(self, size: int | None = -1) -> bytes:
            data = super().read(size)
            if not data:
                raise TimeoutError("koneksi terputus")
            return data

    monkeypatch.setattr(general.urllib.request, "urlopen", lambda *a, **k: _BrokenResponse(b"x" * 5))
    dest = tmp_path / "model.part"
    with pytest.raises(general.GeneralModelError, match="tidak dapat diunduh"):
        general._download("https://example.invalid/model", dest, max_bytes=10)
    assert not dest.exists()


def _identity_scoring_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    count = len(LABELS)
    width = count + len(NULL_PROMPTS)
    prompts = np.eye(count, width, dtype=np.float32)
    nulls = np.zeros((len(NULL_PROMPTS), width), dtype=np.float32)
    for index in range(len(NULL_PROMPTS)):
        nulls[index, count + index] = 1
    return prompts, np.arange(count), nulls


def test_score_embeddings_rejects_mismatched_shapes() -> None:
    prompts, index, nulls = _identity_scoring_inputs()
    with pytest.raises(GeneralModelError):
        score_embeddings(prompts[0][:-1], prompts, index, nulls)
    with pytest.raises(GeneralModelError):
        score_embeddings(prompts[0], prompts, index[:-1], nulls)
    with pytest.raises(GeneralModelError):
        score_embeddings(prompts[0], prompts, index, nulls[:, :-1])
    with pytest.raises(GeneralModelError):
        score_embeddings(prompts[0], prompts, index, nulls[:0])


def test_score_embeddings_rejects_non_finite_embeddings() -> None:
    prompts, index, nulls = _identity_scoring_inputs()
    image = prompts[0].copy()
    image[1] = np.nan
    with pytest.raises(GeneralModelError):
        score_embeddings(image, prompts, index, nulls)


def test_score_embeddings_requires_a_prompt_for_every_label() -> None:
    prompts, index, nulls = _identity_scoring_inputs()
    # Point the last prompt at label 0 too, so the last label gets no score.
    index = index.copy()
    index[-1] = 0
    with pytest.raises(GeneralModelError):
        score_embeddings(prompts[0], prompts, index, nulls)


def test_preprocess_center_crops_a_portrait_photo() -> None:
    # Top third red, middle third green, bottom third blue: the 224 px crop of a
    # 1:3 portrait comes from the middle, so it must be green.
    image = Image.new("RGB", (100, 300), (255, 0, 0))
    image.paste(Image.new("RGB", (100, 100), (0, 255, 0)), (0, 100))
    image.paste(Image.new("RGB", (100, 100), (0, 0, 255)), (0, 200))
    batch = preprocess_general(image)
    assert batch.shape == (1, 3, 224, 224)
    center = batch[0, :, 112, 112] * general.CLIP_STD + general.CLIP_MEAN
    assert np.allclose(center, (0.0, 1.0, 0.0), atol=0.02)


@pytest.mark.parametrize(
    "overrides",
    [
        {"embeddings": np.zeros((4, 3), dtype=np.float32)},
        {"label_index": np.zeros(3, dtype=np.int32)},
    ],
    ids=["wrong-dimension", "index-length"],
)
def test_load_embedding_pack_checks_embedding_shapes(tmp_path: Path, overrides: dict[str, np.ndarray]) -> None:
    with pytest.raises(GeneralModelError):
        load_embedding_pack(_write_pack(tmp_path / "pack.npz", **overrides))


def test_load_embedding_pack_rejects_label_indices_outside_the_list(tmp_path: Path) -> None:
    real = load_embedding_pack()
    index = real["label_index"].copy()
    index[0] = len(LABELS)
    with pytest.raises(GeneralModelError):
        load_embedding_pack(_write_pack(tmp_path / "pack.npz", label_index=index))


def _fake_onnxruntime(session_factory: Callable[..., object]) -> types.ModuleType:
    class _Options:
        pass

    module = types.ModuleType("onnxruntime")
    module.__dict__.update(
        SessionOptions=_Options,
        GraphOptimizationLevel=types.SimpleNamespace(ORT_ENABLE_ALL="all"),
        InferenceSession=session_factory,
    )
    return module


def _real_backend_setup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    session_factory: Callable[..., object],
) -> None:
    monkeypatch.delenv("GENERAL_MODEL_MOCK", raising=False)
    monkeypatch.setitem(sys.modules, "onnxruntime", _fake_onnxruntime(session_factory))
    monkeypatch.setattr(general, "ensure_vision_model", lambda: tmp_path / "model.onnx")


def test_load_backend_builds_a_cpu_session_on_the_verified_weights(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: dict[str, Any] = {}

    class _Input:
        name = "pixel_values"

    class _Session:
        def __init__(self, path: str, sess_options: object, providers: list[str]) -> None:
            calls.update(path=path, providers=providers, options=sess_options)

        def get_inputs(self) -> list[_Input]:
            return [_Input()]

    _real_backend_setup(monkeypatch, tmp_path, _Session)
    backend = general.load_backend()
    assert isinstance(backend, general.GeneralBackend)
    assert calls["path"] == str(tmp_path / "model.onnx")
    assert calls["providers"] == ["CPUExecutionProvider"]
    assert calls["options"].inter_op_num_threads == 1


def test_load_backend_reports_a_session_that_cannot_be_created(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*args: object, **kwargs: object) -> Never:
        raise RuntimeError("bukan model ONNX")

    _real_backend_setup(monkeypatch, tmp_path, broken)
    with pytest.raises(GeneralModelError, match="tidak dapat dimuat"):
        general.load_backend()


def test_load_backend_reports_a_missing_onnxruntime(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GENERAL_MODEL_MOCK", raising=False)
    # None in sys.modules makes `import onnxruntime` raise ImportError.
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(GeneralModelError, match="onnxruntime"):
        general.load_backend()


def test_load_backend_checks_the_label_pack_before_downloading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GENERAL_MODEL_MOCK", raising=False)
    monkeypatch.setattr(general, "embeddings_path", lambda: tmp_path / "hilang.npz")

    def no_download() -> Never:
        raise AssertionError("the model must not be downloaded when the label pack is missing")

    monkeypatch.setattr(general, "ensure_vision_model", no_download)
    with pytest.raises(GeneralModelError, match="Berkas label mode Umum tidak ditemukan"):
        general.load_backend()


def test_mock_backend_rejects_an_unknown_kind(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GENERAL_MODEL_MOCK", "kadang")
    with pytest.raises(GeneralModelError):
        general.load_backend()


def test_softmax_rejects_scores_that_are_not_numbers() -> None:
    with pytest.raises(GeneralModelError, match="Skor label tidak valid"):
        general._softmax(np.array([0.2, np.nan, 0.1]))


def test_softmax_is_stable_for_large_scores() -> None:
    # Subtracting the maximum keeps exp() finite even at LOGIT_SCALE x 10.
    probabilities = general._softmax(np.array([10.0, 9.99, -10.0]))
    assert np.isfinite(probabilities).all()
    assert probabilities.sum() == pytest.approx(1.0)
    assert probabilities[0] > probabilities[1] > probabilities[2]

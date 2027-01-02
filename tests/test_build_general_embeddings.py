"""Unit tests for the General mode embedding builder's helpers (no download, no CLIP)."""

from __future__ import annotations

import hashlib
import io
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_general_embeddings as builder

from general_labels import LABELS, NULL_PROMPTS, GeneralLabel, _article, prompt_texts

if TYPE_CHECKING:
    import urllib.request


def _label(key: str) -> GeneralLabel:
    return next(label for label in LABELS if label.key == key)


def test_hand_written_prompts_are_one_row_each() -> None:
    person = _label("person")
    assert builder.row_sentences(person, "ensemble") == [(text,) for text in person.prompts]


def test_single_template_rows_are_the_prompts_the_app_scores() -> None:
    for label in LABELS:
        rows = builder.row_sentences(label, "single")
        assert [row[0] for row in rows] == list(prompt_texts(label))


def test_ensemble_averages_every_template_into_one_row() -> None:
    apple = _label("apple")
    (row,) = builder.row_sentences(apple, "ensemble")
    assert len(row) == len(builder.ENSEMBLE_TEMPLATES)
    assert row[0] == "a photo of an apple."
    assert "a low resolution photo of an apple." in row
    assert all("{" not in sentence for sentence in row)


@pytest.mark.parametrize(("name", "article"), [("apple", "an"), ("car", "a"), ("Umbrella", "an")])
def test_article_follows_the_first_letter(name: str, article: str) -> None:
    assert _article(name) == article
    # The ensemble sentences must use the same rule as the default prompts.
    assert builder._article is _article


class _Encoding:
    def __init__(self, ids: list[int]) -> None:
        self.ids = ids


class _Tokenizer:
    """Pads every prompt to the context length, or to a wrong length when asked."""

    def __init__(self, length: int = builder.CONTEXT_LENGTH) -> None:
        self.length = length

    def encode(self, prompt: str) -> _Encoding:
        ids = [len(prompt)] + [builder.PAD_ID] * (self.length - 1)
        return _Encoding(ids)


class _TextSession:
    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    def run(self, names: list[str], feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        assert names == ["text_embeds"]
        ids = feeds["input_ids"]
        assert ids.dtype == np.int64
        self.batch_sizes.append(len(ids))
        # A vector of length 2 * prompt length, so every row has a different norm.
        return [np.repeat(ids[:, :1].astype(np.float32) * 2, 3, axis=1)]


def test_embed_batches_prompts_and_returns_unit_vectors() -> None:
    session = _TextSession()
    prompts = [f"a photo of {'x' * index}." for index in range(5)]
    vectors = builder._embed(session, _Tokenizer(), prompts, batch=2)
    assert session.batch_sizes == [2, 2, 1]
    assert vectors.shape == (5, 3)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-6)


def test_encode_rejects_prompts_that_do_not_fill_the_context() -> None:
    with pytest.raises(SystemExit, match="Token length"):
        builder._encode(_Tokenizer(length=builder.CONTEXT_LENGTH + 1), ["a photo of a cat."])


def test_unit_refuses_an_empty_embedding() -> None:
    with pytest.raises(SystemExit, match="Empty text embedding"):
        builder._unit(np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32))


class _Response(io.BytesIO):
    pass


def _serve(monkeypatch: pytest.MonkeyPatch, payload: bytes) -> list[str]:
    requested: list[str] = []

    def urlopen(request: urllib.request.Request, timeout: float) -> _Response:
        requested.append(request.full_url)
        return _Response(payload)

    monkeypatch.setattr(builder.urllib.request, "urlopen", urlopen)
    return requested


def test_cache_file_prefers_the_environment_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    local = tmp_path / "text.onnx"
    local.write_bytes(b"model lokal")
    monkeypatch.setenv("CLIP_TEXT_ONNX", str(local))
    requested = _serve(monkeypatch, b"")
    assert builder._cache_file("CLIP_TEXT_ONNX", "https://example.invalid/t", "t.onnx", "0" * 64) == local
    assert requested == []


def test_cache_file_names_the_variable_when_its_file_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLIP_TEXT_ONNX", str(tmp_path / "hilang.onnx"))
    with pytest.raises(SystemExit, match="CLIP_TEXT_ONNX points to a missing file"):
        builder._cache_file("CLIP_TEXT_ONNX", "https://example.invalid/t", "t.onnx", "0" * 64)


def test_cache_file_expands_a_home_tilde_in_the_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "tokenizer.json").write_text("{}")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CLIP_TOKENIZER", "~/tokenizer.json")
    assert builder._cache_file("CLIP_TOKENIZER", "https://example.invalid/t", "t.json") == tmp_path / "tokenizer.json"


def test_cache_file_downloads_once_and_reuses_a_verified_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CLIP_TEXT_ONNX", raising=False)
    monkeypatch.setenv("GENERAL_MODEL_CACHE", str(tmp_path))
    digest = hashlib.sha256(b"bobot").hexdigest()
    requested = _serve(monkeypatch, b"bobot")
    first = builder._cache_file("CLIP_TEXT_ONNX", "https://example.invalid/t", "t.onnx", digest)
    second = builder._cache_file("CLIP_TEXT_ONNX", "https://example.invalid/t", "t.onnx", digest)
    assert first == second == tmp_path / "t.onnx"
    assert first.read_bytes() == b"bobot"
    assert requested == ["https://example.invalid/t"]


def test_cache_file_keeps_nothing_when_the_checksum_is_wrong(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CLIP_TEXT_ONNX", raising=False)
    monkeypatch.setenv("GENERAL_MODEL_CACHE", str(tmp_path))
    _serve(monkeypatch, b"diubah")
    with pytest.raises(SystemExit, match="SHA-256 mismatch"):
        builder._cache_file("CLIP_TEXT_ONNX", "https://example.invalid/t", "t.onnx", "0" * 64)
    assert list(tmp_path.iterdir()) == []


class _FileTokenizer(_Tokenizer):
    """Stands in for tokenizers.Tokenizer.from_file(...) and records its settings."""

    def __init__(self) -> None:
        super().__init__()
        self.settings: dict[str, int] = {}

    def enable_truncation(self, max_length: int) -> None:
        self.settings["max_length"] = max_length

    def enable_padding(self, length: int, pad_id: int) -> None:
        self.settings["length"] = length
        self.settings["pad_id"] = pad_id


class _ClipTextSession:
    """A different fixed vector per prompt length, `dim` wide."""

    def __init__(self, dim: int = builder.EMBED_DIM) -> None:
        self.dim = dim

    def run(self, names: list[str], feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        firsts = feeds["input_ids"][:, 0]
        rows = [np.random.default_rng(int(first)).normal(size=self.dim) for first in firsts]
        return [np.stack(rows).astype(np.float32)]


def _run_main(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *extra: str,
    dim: int = builder.EMBED_DIM,
) -> tuple[Path, _FileTokenizer]:
    """Run main() with a fake tokenizer and text model; returns the pack path."""
    import types

    import onnxruntime

    tokenizer = _FileTokenizer()
    fake_tokenizers = types.ModuleType("tokenizers")
    fake_tokenizers.__dict__["Tokenizer"] = types.SimpleNamespace(from_file=lambda path: tokenizer)
    monkeypatch.setitem(sys.modules, "tokenizers", fake_tokenizers)
    monkeypatch.setattr(onnxruntime, "InferenceSession", lambda *args, **kwargs: _ClipTextSession(dim))
    cached = tmp_path / "unduhan"
    cached.mkdir()

    def fake_cache_file(env: str, url: str, filename: str, sha256: str) -> Path:
        path = cached / filename
        path.write_bytes(filename.encode())
        return path

    monkeypatch.setattr(builder, "_cache_file", fake_cache_file)
    output = tmp_path / "data" / "pack.npz"
    monkeypatch.setattr(sys, "argv", ["build_general_embeddings.py", "--output", str(output), *extra])
    builder.main()
    return output, tokenizer


def test_main_writes_a_pack_the_app_accepts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import general

    output, _ = _run_main(tmp_path, monkeypatch)
    # The builder and general.load_embedding_pack must agree on the file format.
    pack = general.load_embedding_pack(output)
    assert pack["embeddings"].shape[1] == general.EMBED_DIM
    assert pack["null_embeddings"].shape == (len(NULL_PROMPTS), general.EMBED_DIM)
    np.testing.assert_allclose(np.linalg.norm(pack["embeddings"], axis=1), 1.0, rtol=1e-5)


@pytest.mark.parametrize("templates", ["single", "ensemble"])
def test_main_maps_every_row_to_its_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, templates: str
) -> None:
    output, _ = _run_main(tmp_path, monkeypatch, "--templates", templates)
    with np.load(output) as data:
        label_index = data["label_index"].tolist()
        keys = data["keys"].tolist()
    expected = [
        index for index, label in enumerate(LABELS) for _ in builder.row_sentences(label, templates)
    ]
    assert label_index == expected
    assert keys == [label.key for label in LABELS]


def test_main_pads_and_truncates_to_the_clip_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, tokenizer = _run_main(tmp_path, monkeypatch)
    # Same 77-token, end-of-text padded input the text model was exported for.
    assert tokenizer.settings == {
        "max_length": builder.CONTEXT_LENGTH,
        "length": builder.CONTEXT_LENGTH,
        "pad_id": builder.PAD_ID,
    }


def test_main_prints_the_checksums_of_what_it_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    output, _ = _run_main(tmp_path, monkeypatch, "--templates", "ensemble")
    out = capsys.readouterr().out
    text_model = hashlib.sha256(b"clip-vit-l14-text-int8.onnx").hexdigest()
    tokenizer = hashlib.sha256(b"clip-vit-l14-tokenizer.json").hexdigest()
    # The verify workflow log is the record of which text model built the pack.
    assert f"text model sha256: {text_model}" in out
    assert f"tokenizer sha256: {tokenizer}" in out
    assert f"wrote {output}" in out
    assert "templates=ensemble" in out


def test_main_refuses_a_text_model_of_the_wrong_width(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A ViT-B text model gives 512-d vectors that cannot be compared with ViT-L images.
    with pytest.raises(SystemExit, match="Unexpected embedding size 512"):
        _run_main(tmp_path, monkeypatch, dim=512)
    assert not (tmp_path / "data" / "pack.npz").exists()


def test_committed_pack_rows_follow_the_current_prompts() -> None:
    with np.load(ROOT / "data" / "general_label_embeddings.npz") as data:
        label_index = data["label_index"].tolist()
    expected = [
        index for index, label in enumerate(LABELS) for _ in builder.row_sentences(label, "single")
    ]
    # A prompt added to general_labels.py without a verify run leaves the pack behind.
    assert label_index == expected

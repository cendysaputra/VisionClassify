"""Unit tests for the General mode embedding builder's helpers (no download, no CLIP)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_general_embeddings as builder  # noqa: E402

from general_labels import LABELS, prompt_texts  # noqa: E402


def _label(key: str) -> builder.GeneralLabel:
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
    assert builder._article(name) == article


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

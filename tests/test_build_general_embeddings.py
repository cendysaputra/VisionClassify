"""Unit tests for the General mode embedding builder's helpers (no download, no CLIP)."""

from __future__ import annotations

import sys
from pathlib import Path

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

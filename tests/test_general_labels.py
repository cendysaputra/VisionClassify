"""Integrity of the General mode label list."""

from __future__ import annotations

from general_labels import CATEGORIES, LABELS, NULL_PROMPTS, labels_by_category, prompt_texts


def test_every_label_appears_once_under_its_category():
    grouped = labels_by_category()
    assert [title for title, _labels in grouped] == [title for _key, title in CATEGORIES]
    flattened = [label for _title, labels in grouped for label in labels]
    assert sorted(label.key for label in flattened) == sorted(label.key for label in LABELS)
    titles = dict(CATEGORIES)
    for title, labels in grouped:
        assert labels, f"category {title} has no labels"
        assert all(titles[label.category] == title for label in labels)

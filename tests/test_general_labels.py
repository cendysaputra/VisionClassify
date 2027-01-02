"""Integrity of the General mode label list."""

from __future__ import annotations

from itertools import pairwise

from general_labels import (
    CATEGORIES,
    LABELS,
    NULL_PROMPTS,
    SPECIAL_PROMPTS,
    _article,
    label_by_id,
    labels_by_category,
    prompt_texts,
)


def test_every_label_appears_once_under_its_category() -> None:
    grouped = labels_by_category()
    assert [title for title, _labels in grouped] == [title for _key, title in CATEGORIES]
    flattened = [label for _title, labels in grouped for label in labels]
    assert sorted(label.key for label in flattened) == sorted(label.key for label in LABELS)
    titles = dict(CATEGORIES)
    for title, labels in grouped:
        assert labels, f"category {title} has no labels"
        assert all(titles[label.category] == title for label in labels)


def test_label_names_are_tidy() -> None:
    for label in LABELS:
        assert label.name_id, label
        assert label.name_id == label.name_id.strip(), label.name_id
        assert label.name_id[0].isupper(), label.name_id
        assert label.name_en == label.name_en.strip() == label.name_en.lower()
        assert "  " not in label.name_id, label.name_id
        assert "  " not in label.name_en, label.name_en
    lower_ids = [label.name_id.lower() for label in LABELS]
    # label_by_id() maps names back to labels, so names must not differ only by case.
    assert len(lower_ids) == len(set(lower_ids))


def test_prompts_are_sentences_and_differ_from_null_prompts() -> None:
    every_prompt = [prompt for label in LABELS for prompt in prompt_texts(label)]
    assert all(prompt.endswith(".") and prompt == prompt.strip() for prompt in every_prompt)
    # A label prompt equal to a null prompt would make every match look unsure.
    assert not set(every_prompt) & set(NULL_PROMPTS)
    assert len(set(NULL_PROMPTS)) == len(NULL_PROMPTS)


def test_every_custom_prompt_set_names_a_label() -> None:
    keys = {label.key for label in LABELS}
    assert set(SPECIAL_PROMPTS) <= keys
    for label in LABELS:
        assert label.prompts == SPECIAL_PROMPTS.get(label.key, ())


def test_label_keys_are_unique() -> None:
    keys = [label.key for label in LABELS]
    assert len(keys) == len(set(keys))
    assert all(key == key.strip() and key for key in keys)


def test_no_two_labels_share_a_prompt() -> None:
    owner: dict[str, str] = {}
    for label in LABELS:
        prompts = prompt_texts(label)
        assert len(prompts) == len(set(prompts)), label.key
        for prompt in prompts:
            assert owner.setdefault(prompt, label.key) == label.key, prompt


def test_prompts_use_the_right_article() -> None:
    for label in LABELS:
        for prompt in (*prompt_texts(label), *NULL_PROMPTS):
            words = prompt.rstrip(".").split()
            assert words[0] in ("a", "an"), prompt
            # Every article, not only the first: in "a photo of an apple." the one that
            # depends on the label is the second.
            for article, following in pairwise(words):
                if article in ("a", "an"):
                    assert article == _article(following), prompt


def test_category_keys_and_titles_are_unique() -> None:
    category_keys = [key for key, _title in CATEGORIES]
    titles = [title for _key, title in CATEGORIES]
    assert len(category_keys) == len(set(category_keys))
    assert len(titles) == len(set(titles))
    assert {label.category for label in LABELS} == set(category_keys)


def test_label_by_id_finds_every_label() -> None:
    for label in LABELS:
        assert label_by_id(label.name_id) is label
    assert label_by_id("Bukan label") is None
    assert label_by_id("") is None


def test_labels_without_custom_prompts_get_one_default_prompt() -> None:
    plain = [label for label in LABELS if label.key not in SPECIAL_PROMPTS]
    assert plain
    for label in plain:
        assert prompt_texts(label) == (f"a photo of {_article(label.name_en)} {label.name_en}.",)


def test_labels_cannot_be_changed_at_runtime() -> None:
    import dataclasses

    import pytest

    label = LABELS[0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        label.name_id = "Diubah"  # type: ignore[misc]
    assert isinstance(LABELS, tuple)
    assert all(isinstance(item.prompts, tuple) for item in LABELS)

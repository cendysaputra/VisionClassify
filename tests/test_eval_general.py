"""Unit tests for the General mode evaluation script's helpers (no download, no CLIP)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import eval_general as evaluator  # noqa: E402

from general_labels import LABELS  # noqa: E402

KEYS = [label.key for label in LABELS]


def _index(key: str) -> int:
    return KEYS.index(key)


def test_every_label_category_has_an_english_report_name() -> None:
    assert {label.category for label in LABELS} == set(evaluator.CATEGORY_EN)


def test_score_pack_counts_top1_top5_and_the_subset() -> None:
    count = len(LABELS)
    prompts = np.eye(count, dtype=np.float32)
    label_index = np.arange(count)
    house, rock, apple = _index("house"), _index("rock"), _index("apple")
    targets = np.array([house, rock, apple])
    embeds = np.zeros((3, count), dtype=np.float32)
    embeds[0, house] = 1.0  # right
    embeds[1, rock] = 0.6  # second place behind the house
    embeds[1, house] = 0.9
    embeds[2, _index("cat")] = 1.0  # wrong, apple nowhere near the top 5
    subset = np.zeros(count, dtype=bool)
    subset[[rock, apple]] = True  # the house is outside the subset

    scores = evaluator._score_pack(embeds, targets, subset, prompts, label_index)

    assert scores["top1_256"] == 1
    assert scores["top5_256"] == 2
    # Within the subset the rock wins once the house can no longer be picked;
    # the house itself is outside the subset, so it never counts there.
    assert scores["top1_51"] == 1
    assert scores["per_category_top1"] == {"Buildings": 1.0, "Food": 0.0, "Nature": 0.0}
    assert scores["per_category_top5"] == {"Buildings": 1.0, "Food": 0.0, "Nature": 1.0}


def test_score_pack_takes_the_best_prompt_row_of_each_label() -> None:
    count = len(LABELS)
    rock = _index("rock")
    # Two rows for every label; the rock's second row is the one that matches.
    prompts = np.zeros((2 * count, count + 1), dtype=np.float32)
    prompts[np.arange(count), np.arange(count)] = 1.0
    prompts[count + rock, count] = 1.0
    label_index = np.concatenate([np.arange(count), np.arange(count)])
    embeds = np.zeros((1, count + 1), dtype=np.float32)
    embeds[0, count] = 1.0
    scores = evaluator._score_pack(
        embeds, np.array([rock]), np.ones(count, dtype=bool), prompts, label_index
    )
    assert scores["top1_256"] == 1
    assert scores["top1_51"] == 1


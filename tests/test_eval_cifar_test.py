"""Unit tests for the CIFAR-10 evaluation script's helpers (no download, no model)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import eval_cifar_test as evaluator  # noqa: E402

from classify import CLASS_NAMES, preprocess  # noqa: E402


def test_confusion_counts_each_label_prediction_pair() -> None:
    labels = np.array([0, 0, 1, 9, 9, 9])
    predicted = np.array([0, 1, 1, 9, 9, 0])
    matrix = evaluator.confusion(labels, predicted)
    assert len(matrix) == 10
    assert all(len(row) == 10 for row in matrix)
    assert matrix[0][0] == 1
    assert matrix[0][1] == 1
    assert matrix[1][1] == 1
    assert matrix[9][9] == 2
    assert matrix[9][0] == 1
    assert sum(map(sum, matrix)) == len(labels)


def test_per_class_is_recall_per_true_class() -> None:
    labels = np.repeat(np.arange(10), 4)
    predicted = labels.copy()
    predicted[:3] = 5  # three of the four airplanes go wrong
    scores = evaluator.per_class(evaluator.confusion(labels, predicted))
    assert list(scores) == list(CLASS_NAMES)
    assert scores[CLASS_NAMES[0]] == pytest.approx(0.25)
    assert all(scores[name] == 1.0 for name in CLASS_NAMES[1:])

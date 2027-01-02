"""Live CLIP tests."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from PIL import Image

import general
from classify import load_image

if TYPE_CHECKING:
    from classify import Prediction

pytestmark = pytest.mark.skipif(
    os.environ.get("GENERAL_LIVE") != "1",
    reason="Set GENERAL_LIVE=1 untuk mengunduh CLIP dan menguji foto sungguhan",
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
# What general.load_backend() returns.
LiveBackend = general.GeneralBackend | general._FixedBackend


@pytest.fixture(scope="module")
def backend() -> LiveBackend:
    loaded = general.load_backend()
    # With GENERAL_MODEL_MOCK=unsure the noise test would pass against a fixed answer.
    if not isinstance(loaded, general.GeneralBackend):
        pytest.fail("GENERAL_MODEL_MOCK is set; unset it to test the real CLIP model")
    return loaded


def _predict(backend: LiveBackend, name: str) -> Prediction:
    # The app's decoder, so the photos reach the model the way an upload does.
    with (FIXTURES / name).open("rb") as handle:
        return backend.predict(load_image(handle))


def test_person_photo_is_a_person(backend: LiveBackend) -> None:
    prediction = _predict(backend, "person.jpg")
    assert prediction.label in {"Pria", "Orang", "Wanita"}
    assert not prediction.low_confidence
    assert len(prediction.ranking) >= 5
    assert prediction.ranking[0].probability > prediction.ranking[1].probability


def test_house_photo_is_a_house(backend: LiveBackend) -> None:
    prediction = _predict(backend, "house.jpg")
    assert prediction.label in {"Rumah", "Pondok"}
    assert not prediction.low_confidence
    assert prediction.ranking[0].probability > prediction.ranking[1].probability


def test_rock_photo_is_a_rock(backend: LiveBackend) -> None:
    prediction = _predict(backend, "rock.jpg")
    assert prediction.label == "Batu"
    assert not prediction.low_confidence
    assert prediction.ranking[0].probability > prediction.ranking[1].probability


def test_noise_is_not_sure(backend: LiveBackend) -> None:
    rng = np.random.default_rng(0)
    image = Image.fromarray(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8))
    prediction = backend.predict(image)
    assert prediction.low_confidence
    assert len(prediction.ranking) >= 5

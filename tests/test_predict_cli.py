import io
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import predict  # noqa: E402
from classify import Prediction, RankedClass  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"


class _Backend:
    def __init__(self, prediction: Prediction):
        self.prediction = prediction
        self.sizes = []

    def predict(self, image):
        self.sizes.append(image.size)
        return self.prediction


def _prediction(label="Kapal", confidence=0.91, low=False) -> Prediction:
    ranking = (
        RankedClass(label, confidence),
        RankedClass("Truk", 0.06),
        RankedClass("Mobil", 0.03),
    )
    return Prediction(label, confidence, low, ranking)


def _png(path: Path, size=(40, 30)) -> Path:
    buffer = io.BytesIO()
    Image.new("RGB", size, (20, 40, 60)).save(buffer, format="PNG")
    path.write_bytes(buffer.getvalue())
    return path


@pytest.fixture
def backend(monkeypatch):
    fake = _Backend(_prediction())
    monkeypatch.setattr(predict, "load_cifar_backend", lambda: fake)
    return fake


def test_prints_one_line_per_image(tmp_path, backend, capsys):
    first = _png(tmp_path / "a.png")
    second = _png(tmp_path / "b.png", size=(10, 10))
    assert predict.main([str(first), str(second)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines == [f"{first}: Kapal (91.00%)", f"{second}: Kapal (91.00%)"]
    assert backend.sizes == [(40, 30), (10, 10)]


def test_unsure_predictions_are_marked():
    line = predict.format_prediction(Path("x.png"), _prediction(confidence=0.3, low=True))
    assert line == "x.png: Kapal (30.00%) [tidak yakin]"

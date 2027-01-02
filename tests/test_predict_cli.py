import io
import sys
from pathlib import Path
from typing import Never

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import predict

from classify import Prediction, RankedClass, load_cifar_backend


class _Backend:
    def __init__(self, prediction: Prediction):
        self.prediction = prediction
        self.sizes: list[tuple[int, int]] = []

    def predict(self, image: Image.Image) -> Prediction:
        self.sizes.append(image.size)
        return self.prediction


def _prediction(label: str = "Kapal", confidence: float = 0.91, *, low: bool = False) -> Prediction:
    ranking = (
        RankedClass(label, confidence),
        RankedClass("Truk", 0.06),
        RankedClass("Mobil", 0.03),
    )
    return Prediction(label, confidence, low_confidence=low, ranking=ranking)


def _png(path: Path, size: tuple[int, int] = (40, 30)) -> Path:
    buffer = io.BytesIO()
    Image.new("RGB", size, (20, 40, 60)).save(buffer, format="PNG")
    path.write_bytes(buffer.getvalue())
    return path


@pytest.fixture
def backend(monkeypatch: pytest.MonkeyPatch) -> _Backend:
    fake = _Backend(_prediction())
    monkeypatch.setattr(predict, "load_cifar_backend", lambda: fake)
    return fake


def test_prints_one_line_per_image(tmp_path: Path, backend: _Backend, capsys: pytest.CaptureFixture[str]) -> None:
    first = _png(tmp_path / "a.png")
    second = _png(tmp_path / "b.png", size=(10, 10))
    assert predict.main([str(first), str(second)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines == [f"{first}: Kapal (91.00%)", f"{second}: Kapal (91.00%)"]
    assert backend.sizes == [(40, 30), (10, 10)]


def test_unsure_predictions_are_marked() -> None:
    line = predict.format_prediction(Path("x.png"), _prediction(confidence=0.3, low=True))
    assert line == "x.png: Kapal (30.00%) [tidak yakin]"


def test_top_lists_the_next_guesses(tmp_path: Path, backend: _Backend, capsys: pytest.CaptureFixture[str]) -> None:
    image = _png(tmp_path / "a.png")
    assert predict.main([str(image), "--top", "3"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        f"{image}: Kapal (91.00%)",
        "  2. Truk (6.00%)",
        "  3. Mobil (3.00%)",
    ]


def test_top_must_be_positive(tmp_path: Path, backend: _Backend) -> None:
    with pytest.raises(SystemExit) as exit_info:
        predict.main([str(_png(tmp_path / "a.png")), "--top", "0"])
    assert exit_info.value.code == 2


def test_json_output_lists_every_file(tmp_path: Path, backend: _Backend, capsys: pytest.CaptureFixture[str]) -> None:
    import json

    first = _png(tmp_path / "a.png")
    second = _png(tmp_path / "b.png")
    assert predict.main([str(first), str(second), "--json", "--top", "2"]) == 0
    records = json.loads(capsys.readouterr().out)
    assert [record["file"] for record in records] == [str(first), str(second)]
    assert records[0] == {
        "file": str(first),
        "label": "Kapal",
        "probability": 0.91,
        "low_confidence": False,
        "top": [{"label": "Kapal", "probability": 0.91}, {"label": "Truk", "probability": 0.06}],
    }


def test_umum_mode_uses_the_general_backend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("GENERAL_MODEL_MOCK", "sure")
    monkeypatch.setattr(predict, "load_cifar_backend", lambda: pytest.fail("CIFAR-10 loaded"))
    image = _png(tmp_path / "rumah.png")
    assert predict.main(["--mode", "umum", str(image)]) == 0
    assert capsys.readouterr().out.strip() == f"{image}: Rumah (53.00%)"


def test_folders_expand_to_their_images(tmp_path: Path, backend: _Backend, capsys: pytest.CaptureFixture[str]) -> None:
    folder = tmp_path / "foto"
    folder.mkdir()
    _png(folder / "b.PNG")
    _png(folder / "a.png")
    (folder / "catatan.txt").write_text("bukan gambar")
    (folder / "sub").mkdir()
    _png(folder / "sub" / "c.png")
    assert predict.main([str(folder)]) == 0
    printed = [line.split(":")[0] for line in capsys.readouterr().out.splitlines()]
    assert printed == [str(folder / "a.png"), str(folder / "b.PNG")]


def test_folders_skip_hidden_files(tmp_path: Path, backend: _Backend, capsys: pytest.CaptureFixture[str]) -> None:
    folder = tmp_path / "foto"
    folder.mkdir()
    _png(folder / "a.png")
    (folder / "._a.png").write_bytes(b"\x00\x05\x16\x07 metadata macOS")
    assert predict.main([str(folder)]) == 0
    captured = capsys.readouterr()
    assert captured.out.splitlines()[0].startswith(str(folder / "a.png"))
    assert captured.err == ""


def test_a_hidden_file_named_directly_is_still_classified(tmp_path: Path, backend: _Backend) -> None:
    hidden = _png(tmp_path / ".tersembunyi.png")
    assert predict.expand_paths([hidden]) == [hidden]


def test_bad_files_are_reported_and_set_the_exit_code(
    tmp_path: Path,
    backend: _Backend,
    capsys: pytest.CaptureFixture[str],
) -> None:
    good = _png(tmp_path / "a.png")
    broken = tmp_path / "rusak.png"
    broken.write_bytes(b"bukan gambar")
    missing = tmp_path / "hilang.jpg"
    assert predict.main([str(broken), str(good), str(missing)]) == 1
    captured = capsys.readouterr()
    assert captured.out.splitlines() == [f"{good}: Kapal (91.00%)"]
    errors = captured.err.splitlines()
    assert errors[0] == f"{broken}: Gambar tidak dapat dibaca. Gunakan file JPG, PNG, atau WEBP yang valid."
    assert errors[1].startswith(f"{missing}: ")


def test_empty_folder_fails_before_loading_a_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(predict, "load_backend", lambda mode: pytest.fail("model loaded"))
    with pytest.raises(SystemExit) as exit_info:
        predict.main([str(tmp_path)])
    assert exit_info.value.code == 2
    assert "tidak ada berkas" in capsys.readouterr().err


def test_photos_are_turned_upright_like_in_the_app(tmp_path: Path, backend: _Backend) -> None:
    image = Image.new("RGB", (40, 30), (20, 40, 60))
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation: rotate 90 degrees clockwise to view.
    path = tmp_path / "miring.jpg"
    image.save(path, format="JPEG", exif=exif)
    assert predict.main([str(path)]) == 0
    assert backend.sizes == [(30, 40)]


def test_top_larger_than_the_ranking_lists_every_guess_once() -> None:
    text = predict.format_prediction(Path("x.png"), _prediction(), top=10)
    assert text.splitlines() == ["x.png: Kapal (91.00%)", "  2. Truk (6.00%)", "  3. Mobil (3.00%)"]
    record = predict.prediction_record(Path("x.png"), _prediction(), top=10)
    assert [item["label"] for item in record["top"]] == ["Kapal", "Truk", "Mobil"]


def test_json_probabilities_are_rounded_to_six_digits() -> None:
    prediction = Prediction(
        "Kapal", 0.123456789, low_confidence=False, ranking=(RankedClass("Kapal", 0.123456789),)
    )
    record = predict.prediction_record(Path("x.png"), prediction)
    assert record["probability"] == 0.123457
    assert record["top"] == [{"label": "Kapal", "probability": 0.123457}]


def test_top_refuses_text_that_is_not_a_number(
    tmp_path: Path, backend: _Backend, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        predict.main([str(_png(tmp_path / "a.png")), "--top", "dua"])
    assert exit_info.value.code == 2
    assert "--top" in capsys.readouterr().err
    assert backend.sizes == []


def test_files_and_folders_keep_the_order_given(tmp_path: Path, backend: _Backend) -> None:
    folder = tmp_path / "foto"
    folder.mkdir()
    _png(folder / "b.png")
    _png(folder / "a.png")
    last = _png(tmp_path / "z.png")
    first = _png(tmp_path / "y.png")
    assert predict.expand_paths([first, folder, last]) == [first, folder / "a.png", folder / "b.png", last]


def test_json_keeps_non_ascii_labels_readable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = _Backend(_prediction(label="Kafé"))
    monkeypatch.setattr(predict, "load_cifar_backend", lambda: fake)
    assert predict.main([str(_png(tmp_path / "a.png")), "--json"]) == 0
    out = capsys.readouterr().out
    assert '"label": "Kafé"' in out
    assert "\\u" not in out


def test_json_output_when_every_file_fails(
    tmp_path: Path, backend: _Backend, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    broken = tmp_path / "rusak.png"
    broken.write_bytes(b"bukan gambar")
    assert predict.main([str(broken), "--json"]) == 1
    captured = capsys.readouterr()
    assert json.loads(captured.out) == []
    assert captured.err.startswith(f"{broken}: ")


def test_files_are_decoded_from_the_open_file_not_read_whole(
    tmp_path: Path, backend: _Backend, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_read_bytes(self: Path) -> bytes:
        raise AssertionError("the whole file must not be read into memory first")

    photo = _png(tmp_path / "foto.png")
    monkeypatch.setattr(Path, "read_bytes", no_read_bytes)
    assert predict.main([str(photo)]) == 0
    assert backend.sizes == [(40, 30)]


def test_a_model_that_fails_to_load_prints_its_message_not_a_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import general

    def offline(mode: str) -> Never:
        raise general.GeneralModelError("Model umum tidak dapat diunduh.")

    monkeypatch.setattr(predict, "load_backend", offline)
    assert predict.main(["--mode", "umum", str(_png(tmp_path / "foto.png"))]) == 2
    assert "Model tidak dapat dimuat: Model umum tidak dapat diunduh." in capsys.readouterr().err


def test_a_missing_cifar_model_names_the_file_instead_of_a_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "model_vit_cifar10.onnx"
    monkeypatch.setattr(predict, "load_cifar_backend", lambda: load_cifar_backend(missing))
    assert predict.main([str(_png(tmp_path / "foto.png"))]) == 2
    assert f"Berkas model tidak ditemukan: {missing}" in capsys.readouterr().err

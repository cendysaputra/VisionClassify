"""Unit tests for the CIFAR-10 evaluation script's helpers (no download, no model)."""

from __future__ import annotations

import io
import json
import pickle
import sys
import tarfile
from pathlib import Path
from typing import Never

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import eval_cifar_test as evaluator

from classify import CLASS_NAMES, TTA_POLICIES, TTA_POLICY, preprocess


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


def test_preprocess_batch_matches_the_app_for_cifar_sized_images() -> None:
    rng = np.random.default_rng(0)
    images = rng.integers(0, 256, (3, 32, 32, 3), dtype=np.uint8)
    batch = evaluator.preprocess_batch(images)
    assert batch.shape == (3, 3, 224, 224)
    assert batch.dtype == np.float32
    for raw, row in zip(images, batch, strict=True):
        # The eval must see exactly what the app feeds the model for the same picture.
        np.testing.assert_array_equal(row, preprocess(Image.fromarray(raw))[0])


class _ColorBackend:
    """Predicts class (pixel value % 10) for flat-coloured images and records batch sizes."""

    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    def predict_logits(self, batch: np.ndarray) -> np.ndarray:
        self.batch_sizes.append(len(batch))
        pixel = np.rint((batch[:, 0, 0, 0] * 0.5 + 0.5) * 255).astype(np.int64)
        logits = np.zeros((len(batch), 10), dtype=np.float32)
        logits[np.arange(len(batch)), pixel % 10] = 5.0
        return logits


def _flat_images(values: list[int]) -> np.ndarray:
    return np.stack([np.full((32, 32, 3), value, dtype=np.uint8) for value in values])


def test_predict_returns_one_class_per_image_for_every_policy(capsys: pytest.CaptureFixture[str]) -> None:
    values = [10, 21, 32, 43, 54]
    backend = _ColorBackend()
    predicted = evaluator.predict(backend, _flat_images(values), batch_size=4, policies=("single", "flip"))
    expected = [value % 10 for value in values]
    assert predicted["single"].tolist() == expected
    assert predicted["flip"].tolist() == expected
    assert "[flip] 5/5" in capsys.readouterr().out


def test_predict_keeps_views_times_images_within_the_batch_size() -> None:
    backend = _ColorBackend()
    evaluator.predict(backend, _flat_images([1, 2, 3, 4, 5]), batch_size=4, policies=("flip",))
    # Two views per image: two images (four views) per call, then the last one.
    assert backend.batch_sizes == [4, 4, 2]


def _test_batch_bytes(count: int) -> bytes:
    entry = {
        b"data": np.zeros((count, 3 * 32 * 32), dtype=np.uint8),
        b"labels": [index % 10 for index in range(count)],
    }
    return pickle.dumps(entry)


def _archive(path: Path, members: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w:gz") as tar:
        for name, payload in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    return path


def _no_download(*args: object, **kwargs: object) -> Never:
    raise AssertionError("must not download")


def test_ensure_test_batch_uses_an_extracted_batch_without_downloading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "cifar-10-batches-py"
    folder.mkdir()
    (folder / "test_batch").write_bytes(b"ada")
    monkeypatch.setattr(evaluator, "download", _no_download)
    assert evaluator.ensure_test_batch(tmp_path) == folder / "test_batch"


def test_ensure_test_batch_deletes_an_archive_with_the_wrong_checksum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = _archive(tmp_path / "cifar-10-python.tar.gz", {"cifar-10-batches-py/test_batch": b"palsu"})
    monkeypatch.setattr(evaluator, "download", _no_download)
    with pytest.raises(RuntimeError, match="MD5 mismatch"):
        evaluator.ensure_test_batch(tmp_path)
    # A corrupt download must not block the next run.
    assert not archive.exists()


def test_load_test_extracts_a_verified_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    archive = _archive(
        tmp_path / "cifar-10-python.tar.gz",
        {"cifar-10-batches-py/test_batch": _test_batch_bytes(10000)},
    )
    monkeypatch.setattr(evaluator, "CIFAR_MD5", evaluator.file_digest(archive, "md5"))
    monkeypatch.setattr(evaluator, "download", _no_download)
    images, labels = evaluator.load_test(tmp_path)
    assert images.shape == (10000, 32, 32, 3)
    assert labels[:12].tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1]


def test_ensure_test_batch_downloads_a_missing_archive_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = _archive(tmp_path / "source.tar.gz", {"cifar-10-batches-py/test_batch": _test_batch_bytes(10)})
    calls: list[tuple[str, Path]] = []

    def fake_download(url: str, dest: Path) -> None:
        calls.append((url, Path(dest)))
        Path(dest).write_bytes(source.read_bytes())

    root = tmp_path / "data"
    monkeypatch.setattr(evaluator, "CIFAR_MD5", evaluator.file_digest(source, "md5"))
    monkeypatch.setattr(evaluator, "download", fake_download)
    assert evaluator.ensure_test_batch(root) == root / "cifar-10-batches-py" / "test_batch"
    assert calls == [(evaluator.CIFAR_URL, root / "cifar-10-python.tar.gz")]
    # The extracted batch is reused, so a second run does not download again.
    monkeypatch.setattr(evaluator, "download", _no_download)
    evaluator.ensure_test_batch(root)


def test_ensure_test_batch_reports_an_archive_without_the_test_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = _archive(tmp_path / "cifar-10-python.tar.gz", {"cifar-10-batches-py/data_batch_1": b"latih"})
    monkeypatch.setattr(evaluator, "CIFAR_MD5", evaluator.file_digest(archive, "md5"))
    monkeypatch.setattr(evaluator, "download", _no_download)
    with pytest.raises(FileNotFoundError, match="test_batch"):
        evaluator.ensure_test_batch(tmp_path)


def test_load_test_rejects_a_batch_of_the_wrong_size(tmp_path: Path) -> None:
    folder = tmp_path / "cifar-10-batches-py"
    folder.mkdir()
    (folder / "test_batch").write_bytes(_test_batch_bytes(10))
    with pytest.raises(RuntimeError, match="Unexpected test shape"):
        evaluator.load_test(tmp_path)


def test_archive_members_that_leave_the_data_folder_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "data"
    root.mkdir()
    archive = _archive(root / "cifar-10-python.tar.gz", {"../lolos.txt": b"x"})
    monkeypatch.setattr(evaluator, "CIFAR_MD5", evaluator.file_digest(archive, "md5"))
    with pytest.raises(tarfile.OutsideDestinationError):
        evaluator.ensure_test_batch(root)
    assert not (tmp_path / "lolos.txt").exists()


def _run_main(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *extra: str,
    wrong: int = 0,
) -> Path:
    """Run main() on fake data: 1000 images per class, `wrong` airplanes called cats."""
    model = tmp_path / "model.onnx"
    model.write_bytes(b"model palsu")
    labels = np.repeat(np.arange(10, dtype=np.int64), 1000)
    images = np.zeros((len(labels), 32, 32, 3), dtype=np.uint8)

    def fake_predict(
        backend: object, images_uint8: np.ndarray, batch_size: int, policies: tuple[str, ...]
    ) -> dict[str, np.ndarray]:
        assert len(images_uint8) == len(labels)
        predicted = labels.copy()
        predicted[:wrong] = 3
        return dict.fromkeys(policies, predicted)

    monkeypatch.setattr(evaluator, "ROOT", tmp_path)
    monkeypatch.setattr(evaluator, "load_cifar_backend", lambda path: object())
    monkeypatch.setattr(evaluator, "load_test", lambda root: (images, labels))
    monkeypatch.setattr(evaluator, "predict", fake_predict)
    monkeypatch.setattr(sys, "argv", ["eval_cifar_test.py", "--model", str(model), *extra])
    evaluator.main()
    return tmp_path / "results"


def test_main_without_write_results_only_prints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    results = _run_main(tmp_path, monkeypatch, wrong=50)
    out = capsys.readouterr().out
    assert f"test {TTA_POLICY} (app): 9950/10000 = 0.9950" in out
    assert f"  {CLASS_NAMES[0]}: 0.9500" in out
    # A plain run must never touch the committed results.
    assert not results.exists()


def test_main_write_results_records_accuracy_and_confusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    results = _run_main(tmp_path, monkeypatch, "--write-results", wrong=50)
    metrics = json.loads((results / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["test_images"] == 10000
    assert metrics["app_inference"] == TTA_POLICY
    assert metrics["test_correct"] == {TTA_POLICY: 9950}
    assert metrics["test_accuracy"] == {TTA_POLICY: 0.995}
    assert metrics["per_class_test_accuracy"][CLASS_NAMES[0]] == 0.95
    assert metrics["confusion_matrix"][0][3] == 50
    assert metrics["confusion_matrix"][0][0] == 950
    assert metrics["batch_size"] == 1


def test_main_write_results_names_the_model_by_its_checksum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    results = _run_main(tmp_path, monkeypatch, "--write-results")
    model = tmp_path / "model.onnx"
    digest = evaluator.sha256(model)
    metrics = json.loads((results / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["model_file"] == "model.onnx"
    assert metrics["model_sha256"] == digest
    assert metrics["model_bytes"] == model.stat().st_size
    # Same "<sha256>  <name>" line sha256sum prints, so it can be checked with sha256sum -c.
    assert (results / "model_sha256.txt").read_text(encoding="utf-8") == f"{digest}  model.onnx\n"


def test_main_write_results_draws_the_confusion_matrix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    results = _run_main(tmp_path, monkeypatch, "--write-results", wrong=50)
    metrics = json.loads((results / "metrics.json").read_text(encoding="utf-8"))
    # The path is stored relative to the repository, as the README links it.
    assert metrics["confusion_matrix_png"] == "results/confusion_matrix_tta.png"
    png = tmp_path / metrics["confusion_matrix_png"]
    with Image.open(png) as image:
        assert image.format == "PNG"
        # Ten 86-pixel cells plus the label margins.
        assert image.size == (108 + 10 * 86 + 20, 78 + 10 * 86 + 36)


def test_main_titles_the_confusion_matrix_with_the_policy_it_shows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    drawn: list[str] = []
    real = evaluator.save_confusion_png

    def spy(matrix: list[list[int]], path: Path, policy: str) -> None:
        drawn.append(policy)
        real(matrix, path, policy)

    monkeypatch.setattr(evaluator, "save_confusion_png", spy)
    # Without the app's policy in the run, the first policy given is recorded and drawn.
    _run_main(tmp_path, monkeypatch, "--write-results", "--policies", "flip")
    assert drawn == ["flip"]


def _write_train_run(tmp_path: Path, model_sha256: str) -> None:
    provenance = tmp_path / "results" / "provenance"
    provenance.mkdir(parents=True)
    record = {
        "script": "scripts/train_cifar10_dinov2.py",
        "base_model": "facebook/dinov2-with-registers-base",
        "model_architecture": "DINOv2-B/14 + linear head (ONNX)",
        "model_sha256": model_sha256,
        "test_set_used_for_training": False,
        "test_set_used_for_selection": False,
    }
    (provenance / "train_run.json").write_text(json.dumps(record), encoding="utf-8")


def test_main_takes_provenance_from_the_matching_train_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "model.onnx").write_bytes(b"model palsu")
    _write_train_run(tmp_path, evaluator.sha256(tmp_path / "model.onnx"))
    results = _run_main(tmp_path, monkeypatch, "--write-results")
    metrics = json.loads((results / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["model_architecture"] == "DINOv2-B/14 + linear head (ONNX)"
    assert metrics["source_model"] == (
        "scripts/train_cifar10_dinov2.py (base: facebook/dinov2-with-registers-base)"
    )
    assert metrics["test_set_used_for_training"] is False
    assert metrics["test_set_used_for_selection"] is False
    assert metrics["provenance"] == "results/provenance/train_run.json"


def test_main_ignores_a_train_run_for_another_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_train_run(tmp_path, "0" * 64)
    results = _run_main(tmp_path, monkeypatch, "--write-results")
    metrics = json.loads((results / "metrics.json").read_text(encoding="utf-8"))
    # AGENTS.md rule 9: unknown is null, never a guessed false.
    assert metrics["test_set_used_for_training"] is None
    assert metrics["test_set_used_for_selection"] is None
    assert metrics["provenance"] == "results/provenance/"
    assert "train_cifar10_dinov2" not in metrics["source_model"]


def test_main_scores_each_policy_once_and_reports_the_app_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = next(policy for policy in TTA_POLICIES if policy != TTA_POLICY)
    results = _run_main(
        tmp_path, monkeypatch, "--write-results", "--policies", other, TTA_POLICY, other
    )
    metrics = json.loads((results / "metrics.json").read_text(encoding="utf-8"))
    assert list(metrics["test_correct"]) == [other, TTA_POLICY]
    # The headline stays the policy the app uses, whatever order the flags came in.
    assert metrics["app_inference"] == TTA_POLICY
    assert metrics["app_views"] == len(TTA_POLICIES[TTA_POLICY])


def test_committed_metrics_have_the_fields_the_eval_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    results = _run_main(tmp_path, monkeypatch, "--write-results")
    written = json.loads((results / "metrics.json").read_text(encoding="utf-8"))
    committed = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))
    # A field added to the script without a verify run would leave README and results apart.
    assert set(committed) == set(written)


def test_main_refuses_an_unknown_policy_before_loading_anything(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(evaluator, "download", _no_download)
    monkeypatch.setattr(sys, "argv", ["eval_cifar_test.py", "--policies", "cermin"])
    with pytest.raises(SystemExit):
        evaluator.main()
    assert "invalid choice: 'cermin'" in capsys.readouterr().err


@pytest.mark.parametrize("size", ["0", "-4"])
def test_main_refuses_a_batch_size_below_one(
    size: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(evaluator, "load_cifar_backend", _no_download)
    monkeypatch.setattr(sys, "argv", ["eval_cifar_test.py", "--batch-size", size])
    with pytest.raises(SystemExit):
        evaluator.main()
    assert "--batch-size must be 1 or more" in capsys.readouterr().err


class _Response(io.BytesIO):
    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def test_download_saves_through_a_part_file_with_a_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, object] = {}

    def urlopen(request: object, timeout: float) -> _Response:
        seen["timeout"] = timeout
        return _Response(b"isi arsip")

    monkeypatch.setattr(evaluator.urllib.request, "urlopen", urlopen)
    dest = tmp_path / "arsip.tar.gz"
    evaluator.download("https://example.invalid/arsip.tar.gz", dest)
    assert dest.read_bytes() == b"isi arsip"
    assert seen["timeout"] == evaluator.DOWNLOAD_TIMEOUT
    assert not (tmp_path / "arsip.tar.gz.part").exists()


def test_download_leaves_nothing_behind_when_the_connection_stalls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Stalled(_Response):
        def read(self, size: int | None = -1) -> bytes:
            raise TimeoutError("timed out")

    monkeypatch.setattr(evaluator.urllib.request, "urlopen", lambda request, timeout: _Stalled())
    dest = tmp_path / "arsip.tar.gz"
    with pytest.raises(TimeoutError):
        evaluator.download("https://example.invalid/arsip.tar.gz", dest)
    assert list(tmp_path.iterdir()) == []


def test_download_stops_a_response_larger_than_the_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(evaluator.urllib.request, "urlopen", lambda request, timeout: _Response(b"x" * 11))
    dest = tmp_path / "arsip.tar.gz"
    with pytest.raises(RuntimeError, match="more than 10 bytes"):
        evaluator.download("https://example.invalid/arsip.tar.gz", dest, max_bytes=10)
    assert list(tmp_path.iterdir()) == []

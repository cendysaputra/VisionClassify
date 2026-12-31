import hashlib
import io
import pickle
import sys
import tarfile
from pathlib import Path
from typing import Never

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import train_cifar10  # noqa: E402


def test_stratified_split_is_balanced_disjoint_and_deterministic() -> None:
    labels = np.repeat(np.arange(10, dtype=np.int64), 50)
    train_a, val_a = train_cifar10.stratified_split_indices(labels, val_size=100, seed=42)
    train_b, val_b = train_cifar10.stratified_split_indices(labels, val_size=100, seed=42)

    assert np.array_equal(train_a, train_b)
    assert np.array_equal(val_a, val_b)
    assert len(train_a) == 400
    assert len(val_a) == 100
    assert set(train_a.tolist()).isdisjoint(set(val_a.tolist()))
    assert set(train_a.tolist()) | set(val_a.tolist()) == set(range(500))
    for cls in range(10):
        assert int((labels[val_a] == cls).sum()) == 10
        assert int((labels[train_a] == cls).sum()) == 40


def test_stratified_split_rejects_bad_val_size() -> None:
    labels = np.repeat(np.arange(10, dtype=np.int64), 5)
    with pytest.raises(ValueError, match=r"val_size \(0\) must be positive"):
        train_cifar10.stratified_split_indices(labels, val_size=0)
    with pytest.raises(ValueError, match=r"val_size \(15\) must be positive"):
        train_cifar10.stratified_split_indices(labels, val_size=15)
    with pytest.raises(ValueError, match=r"val_size \(50\) must be positive"):
        train_cifar10.stratified_split_indices(labels, val_size=50)


def test_train_batches_never_include_test_batch() -> None:
    assert train_cifar10.TRAIN_BATCH_FILES == (
        "data_batch_1",
        "data_batch_2",
        "data_batch_3",
        "data_batch_4",
        "data_batch_5",
    )
    assert all("test" not in name for name in train_cifar10.TRAIN_BATCH_FILES)


def test_provenance_record_marks_test_split_untouched(tmp_path: Path) -> None:
    model_file = tmp_path / "model_vit_cifar10.onnx"
    record = train_cifar10.build_provenance_record(
        output_path=model_file,
        model_sha256="abc123",
        model_bytes=1024,
        train_size=45000,
        val_size=5000,
        best_val_accuracy=0.986,
        best_epoch=4,
        epochs=5,
        batch_size=64,
        learning_rate=5e-5,
        weight_decay=0.01,
        seed=42,
        device="cuda",
    )
    assert record["base_model"] == train_cifar10.BASE_MODEL
    assert record["base_model_revision"] == train_cifar10.BASE_MODEL_REVISION
    assert record["base_model_license"] == "apache-2.0"
    assert record["test_set_used_for_training"] is False
    assert record["test_set_used_for_selection"] is False
    assert record["train_images"] == 45000
    assert record["val_images"] == 5000


def test_a_train_archive_with_the_wrong_checksum_is_deleted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    archive = tmp_path / "cifar-10-python.tar.gz"
    archive.write_bytes(b"unduhan rusak")

    def no_download(*args: object, **kwargs: object) -> Never:
        raise AssertionError("must not download")

    monkeypatch.setattr(train_cifar10.urllib.request, "urlretrieve", no_download)
    with pytest.raises(RuntimeError, match="MD5 mismatch"):
        train_cifar10.ensure_cifar10_train_batches(tmp_path)
    # Kept, the broken file would make every later run fail the same way.
    assert not archive.exists()


def test_training_preprocessing_matches_the_app() -> None:
    from PIL import Image

    from classify import preprocess

    raw = np.random.default_rng(1).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    # The model is trained on exactly what the app feeds it at inference.
    np.testing.assert_array_equal(train_cifar10._preprocess_array(raw), preprocess(Image.fromarray(raw))[0])
    flipped = train_cifar10._preprocess_array(raw, flip=True)
    np.testing.assert_array_equal(flipped, preprocess(Image.fromarray(raw[:, ::-1].copy()))[0])


def _batch_entry(count: int, first_label: int = 0) -> dict[bytes, object]:
    """A CIFAR-10 pickle entry: rows of 3072 bytes in channel-first order."""
    data = np.arange(count * 3072, dtype=np.int64).reshape(count, 3072) % 256
    labels = [(first_label + index) % 10 for index in range(count)]
    return {b"data": data.astype(np.uint8), b"labels": labels}


def _write_batches(folder: Path, per_batch: int = 2) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for offset, name in enumerate(train_cifar10.TRAIN_BATCH_FILES):
        with (folder / name).open("wb") as handle:
            pickle.dump(_batch_entry(per_batch, first_label=offset), handle)


def test_extracted_train_batches_are_reused_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_batches(tmp_path / "cifar-10-batches-py")

    def no_download(*args: object, **kwargs: object) -> Never:
        raise AssertionError("must not download")

    monkeypatch.setattr(train_cifar10.urllib.request, "urlretrieve", no_download)
    # No archive and no test_batch: the five training batches are all it needs.
    assert train_cifar10.ensure_cifar10_train_batches(tmp_path) == tmp_path / "cifar-10-batches-py"
    assert not (tmp_path / "cifar-10-python.tar.gz").exists()


def _make_archive(tmp_path: Path) -> bytes:
    """A small cifar-10-python.tar.gz with the five training batches."""
    source = tmp_path / "source"
    _write_batches(source / "cifar-10-batches-py")
    archive = tmp_path / "built.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(source / "cifar-10-batches-py", arcname="cifar-10-batches-py")
    return archive.read_bytes()


def test_a_missing_train_archive_is_downloaded_checked_and_extracted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _make_archive(tmp_path)
    calls: list[str] = []

    def fake_download(url: str, target: Path) -> None:
        calls.append(url)
        Path(target).write_bytes(payload)

    monkeypatch.setattr(train_cifar10.urllib.request, "urlretrieve", fake_download)
    monkeypatch.setattr(train_cifar10, "CIFAR10_MD5", hashlib.md5(payload).hexdigest())
    data = tmp_path / "data"
    folder = train_cifar10.ensure_cifar10_train_batches(data)

    assert calls == [train_cifar10.CIFAR10_URL]
    assert folder == data / "cifar-10-batches-py"
    assert sorted(path.name for path in folder.iterdir()) == list(train_cifar10.TRAIN_BATCH_FILES)
    # A verified archive stays, so a lost folder is extracted again without a download.
    assert (data / "cifar-10-python.tar.gz").read_bytes() == payload


def test_a_kept_archive_is_extracted_again_without_downloading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _make_archive(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    (data / "cifar-10-python.tar.gz").write_bytes(payload)

    def no_download(*args: object, **kwargs: object) -> Never:
        raise AssertionError("must not download")

    monkeypatch.setattr(train_cifar10.urllib.request, "urlretrieve", no_download)
    monkeypatch.setattr(train_cifar10, "CIFAR10_MD5", hashlib.md5(payload).hexdigest())
    folder = train_cifar10.ensure_cifar10_train_batches(data)
    assert all((folder / name).is_file() for name in train_cifar10.TRAIN_BATCH_FILES)


def test_an_archive_that_writes_outside_the_data_folder_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    archive = data / "cifar-10-python.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        member = tarfile.TarInfo("../outside.txt")
        content = b"tidak boleh keluar"
        member.size = len(content)
        tar.addfile(member, io.BytesIO(content))
    monkeypatch.setattr(train_cifar10, "CIFAR10_MD5", hashlib.md5(archive.read_bytes()).hexdigest())
    # The checksum guards against a corrupt download; the tar filter guards the disk.
    with pytest.raises(tarfile.FilterError):
        train_cifar10.ensure_cifar10_train_batches(data)
    assert not (tmp_path / "outside.txt").exists()


def test_load_train_refuses_a_short_training_set(tmp_path: Path) -> None:
    _write_batches(tmp_path / "cifar-10-batches-py", per_batch=2)
    with pytest.raises(RuntimeError, match="Unexpected train shape"):
        train_cifar10.load_cifar10_train(tmp_path)


def test_stratified_split_rejects_empty_or_2d_labels() -> None:
    with pytest.raises(ValueError, match="non-empty 1D"):
        train_cifar10.stratified_split_indices(np.array([], dtype=np.int64), val_size=10)
    with pytest.raises(ValueError, match="non-empty 1D"):
        train_cifar10.stratified_split_indices(np.zeros((10, 2), dtype=np.int64), val_size=10)


def test_stratified_split_rejects_a_class_with_too_few_images() -> None:
    # Class 1 has 2 images, and a validation share of 2 would take both.
    labels = np.array([0] * 20 + [1] * 2, dtype=np.int64)
    with pytest.raises(ValueError, match="too few samples"):
        train_cifar10.stratified_split_indices(labels, val_size=4)


def test_stratified_split_is_balanced_on_uneven_classes() -> None:
    labels = np.array([0] * 30 + [1] * 12 + [2] * 50, dtype=np.int64)
    train_idx, val_idx = train_cifar10.stratified_split_indices(labels, val_size=15, seed=7)
    assert np.bincount(labels[val_idx]).tolist() == [5, 5, 5]
    assert np.bincount(labels[train_idx]).tolist() == [25, 7, 45]


def test_stratified_split_depends_on_the_seed() -> None:
    labels = np.repeat(np.arange(10, dtype=np.int64), 50)
    _, val_a = train_cifar10.stratified_split_indices(labels, val_size=100, seed=1)
    _, val_b = train_cifar10.stratified_split_indices(labels, val_size=100, seed=2)
    assert not np.array_equal(val_a, val_b)
    assert np.bincount(labels[val_b]).tolist() == [10] * 10


def test_hash_file_matches_hashlib_over_several_chunks(tmp_path: Path) -> None:
    payload = np.random.default_rng(3).integers(0, 256, (5 << 19), dtype=np.uint8).tobytes()
    path = tmp_path / "blob.bin"
    path.write_bytes(payload)
    assert train_cifar10._hash_file(path, "md5") == hashlib.md5(payload).hexdigest()
    assert train_cifar10._hash_file(path, "sha256") == hashlib.sha256(payload).hexdigest()


def test_provenance_record_keeps_hyperparameters_and_checksum(tmp_path: Path) -> None:
    import json
    from datetime import datetime, timedelta

    from classify import MODEL_INPUT_SIZE

    record = train_cifar10.build_provenance_record(
        output_path=tmp_path / "out" / "model.onnx",
        model_sha256="f" * 64,
        model_bytes=2048,
        train_size=45000,
        val_size=5000,
        best_val_accuracy=0.98765432,
        best_epoch=3,
        epochs=5,
        batch_size=64,
        learning_rate=5e-5,
        weight_decay=0.01,
        seed=7,
        device="cpu",
    )
    assert record["model_file"] == "model.onnx"
    assert record["model_sha256"] == "f" * 64
    assert record["best_val_accuracy"] == 0.987654
    assert record["hyperparameters"] == {
        "epochs": 5,
        "batch_size": 64,
        "learning_rate": 5e-5,
        "weight_decay": 0.01,
        "seed": 7,
        "input_size": MODEL_INPUT_SIZE,
        "quantization": "dynamic_int8_quint8",
    }
    created = datetime.fromisoformat(str(record["created_at_utc"]))
    assert created.utcoffset() == timedelta(0)
    assert json.loads(json.dumps(record)) == record


def test_training_preprocessing_layout() -> None:
    from classify import MODEL_INPUT_SIZE

    black = np.zeros((32, 32, 3), dtype=np.uint8)
    white = np.full((32, 32, 3), 255, dtype=np.uint8)
    out = train_cifar10._preprocess_array(black)
    assert out.shape == (3, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE)
    assert out.dtype == np.float32
    assert out.flags["C_CONTIGUOUS"]
    assert float(out.min()) == -1.0
    assert float(train_cifar10._preprocess_array(white).max()) == 1.0


def _parsed_args(monkeypatch: pytest.MonkeyPatch, *argv: str) -> dict[str, object]:
    captured: dict[str, object] = {}
    monkeypatch.setattr(train_cifar10, "train_and_export", lambda args: captured.update(vars(args)))
    monkeypatch.setattr(sys, "argv", ["train_cifar10.py", *argv])
    train_cifar10.main()
    return captured


def test_main_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    from classify import MODEL_FILENAME

    assert _parsed_args(monkeypatch) == {
        "data_dir": str(ROOT / "data"),
        "output": str(ROOT / MODEL_FILENAME),
        "provenance_out": str(ROOT / "results" / "provenance" / "train_run.json"),
        "val_size": 5000,
        "epochs": 5,
        "batch_size": 64,
        "lr": 5e-5,
        "weight_decay": 0.01,
        "label_smoothing": 0.05,
        "seed": 42,
        "num_workers": 2,
        "device": None,
    }


def test_main_passes_flags_on(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    args = _parsed_args(
        monkeypatch,
        "--data-dir",
        str(tmp_path),
        "--val-size",
        "1000",
        "--epochs",
        "2",
        "--lr",
        "1e-4",
        "--seed",
        "7",
        "--device",
        "cpu",
    )
    assert args["data_dir"] == str(tmp_path)
    assert args["val_size"] == 1000
    assert args["epochs"] == 2
    assert args["lr"] == 1e-4
    assert args["seed"] == 7
    assert args["device"] == "cpu"

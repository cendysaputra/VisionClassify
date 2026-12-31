import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import train_cifar10_dinov2 as trainer  # noqa: E402


def test_shard_slice_partitions_total_without_gaps_or_overlap() -> None:
    total = 50000
    num_shards = 20
    covered: list[int] = []
    for idx in range(num_shards):
        start, end = trainer.shard_slice(total, idx, num_shards)
        assert start < end
        covered.extend(range(start, end))
    assert covered == list(range(total))


def test_shard_slice_rejects_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="Invalid shard -1/4"):
        trainer.shard_slice(100, -1, 4)
    with pytest.raises(ValueError, match="Invalid shard 4/4"):
        trainer.shard_slice(100, 4, 4)
    with pytest.raises(ValueError, match="Invalid shard 0/0"):
        trainer.shard_slice(100, 0, 0)


def test_fold_standard_scaler_matches_separate_transform() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(loc=3.0, scale=2.5, size=(16, 12)).astype(np.float32)
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    weight = rng.normal(size=(10, 12)).astype(np.float32)
    bias = rng.normal(size=(10,)).astype(np.float32)

    expected = ((x - mean) / scale) @ weight.T + bias
    w_folded, b_folded = trainer.fold_standard_scaler(weight, bias, mean, scale)
    actual = x @ w_folded.T + b_folded
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)


def test_preprocess_batch_matches_classify_preprocess() -> None:
    from PIL import Image

    from classify import preprocess

    rng = np.random.default_rng(0)
    raw = rng.integers(0, 256, size=(2, 32, 32, 3), dtype=np.uint8)
    batched = trainer.preprocess_batch(raw)
    for i in range(2):
        np.testing.assert_array_equal(batched[i : i + 1], preprocess(Image.fromarray(raw[i])))


def test_preprocess_batch_flip_mirrors_the_image_before_resizing() -> None:
    from PIL import Image

    from classify import preprocess

    rng = np.random.default_rng(1)
    raw = rng.integers(0, 256, size=(2, 32, 32, 3), dtype=np.uint8)
    flipped = trainer.preprocess_batch(raw, flip=True)
    for i in range(2):
        mirrored = Image.fromarray(raw[i]).transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        # The flip view must be what the app would see for a mirrored photo.
        np.testing.assert_array_equal(flipped[i : i + 1], preprocess(mirrored))


def test_shard_slice_spreads_the_remainder_over_the_first_shards() -> None:
    sizes = [end - start for start, end in (trainer.shard_slice(10, i, 4) for i in range(4))]
    # 10 images over 4 runners: no runner does more than one extra image.
    assert sizes == [3, 3, 2, 2]


def test_shard_slice_allows_more_shards_than_images() -> None:
    slices = [trainer.shard_slice(2, i, 3) for i in range(3)]
    assert slices == [(0, 1), (1, 2), (2, 2)]


def test_fold_standard_scaler_survives_a_constant_feature() -> None:
    weight = np.ones((2, 3), dtype=np.float32)
    bias = np.zeros(2, dtype=np.float32)
    mean = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    scale = np.array([1.0, 0.0, 2.0], dtype=np.float32)  # feature 1 never varies
    w_folded, b_folded = trainer.fold_standard_scaler(weight, bias, mean, scale)
    # A zero scale must not put inf or nan into the exported ONNX head.
    assert np.isfinite(w_folded).all()
    assert np.isfinite(b_folded).all()
    assert w_folded.dtype == np.float32


def test_sha256_reads_files_larger_than_one_chunk(tmp_path: Path) -> None:
    import hashlib

    path = tmp_path / "besar.bin"
    payload = bytes(range(256)) * 9000  # a little over 2 MiB, so three reads
    path.write_bytes(payload)
    assert trainer._sha256(path) == hashlib.sha256(payload).hexdigest()


def _write_shards(folder: Path, bounds: list[tuple[int, int]], *, flip: bool = True) -> None:
    """One .npz per [start, end) range; feature value = image index, label = index % 10."""
    folder.mkdir(parents=True, exist_ok=True)
    for number, (start, end) in enumerate(bounds):
        indices = np.arange(start, end, dtype=np.int64)
        features = indices[:, None].astype(np.float32)
        path = folder / f"shard_{number:02d}.npz"
        if flip:
            np.savez(path, indices=indices, features=features, labels=indices % 10, flip_features=-features)
        else:
            np.savez(path, indices=indices, features=features, labels=indices % 10)


def test_load_all_shards_puts_rows_back_in_image_order(tmp_path: Path) -> None:
    # Written out of order and in nested folders, as downloaded artifacts arrive.
    _write_shards(tmp_path / "b", [(25000, 50000)])
    _write_shards(tmp_path / "a", [(0, 25000)])
    features, flip_features, labels = trainer._load_all_shards(tmp_path)
    assert features[:, 0].tolist() == list(range(50000))
    assert flip_features is not None
    assert flip_features[:3, 0].tolist() == [0.0, -1.0, -2.0]
    assert labels[:12].tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1]


def test_load_all_shards_drops_flips_when_a_shard_has_none(tmp_path: Path) -> None:
    _write_shards(tmp_path, [(0, 30000)])
    _write_shards(tmp_path / "tanpa_flip", [(30000, 50000)], flip=False)
    _, flip_features, _ = trainer._load_all_shards(tmp_path)
    # Half the flips would misalign features and labels, so none are used.
    assert flip_features is None


def test_load_all_shards_refuses_missing_or_repeated_images(tmp_path: Path) -> None:
    _write_shards(tmp_path, [(0, 25000), (24999, 49999)])
    with pytest.raises(RuntimeError, match=r"cover indices 0\.\.49999 exactly"):
        trainer._load_all_shards(tmp_path)


def test_load_all_shards_needs_at_least_one_shard(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"No \.npz shard files"):
        trainer._load_all_shards(tmp_path)


def _dispatch(monkeypatch: pytest.MonkeyPatch, *argv: str) -> tuple[str, object]:
    seen: list[tuple[str, object]] = []
    monkeypatch.setattr(trainer, "cmd_extract", lambda args: seen.append(("extract", args)))
    monkeypatch.setattr(trainer, "cmd_train", lambda args: seen.append(("train", args)))
    monkeypatch.setattr(sys, "argv", ["train_cifar10_dinov2.py", *argv])
    trainer.main()
    (call,) = seen
    return call


def test_main_extract_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    command, args = _dispatch(
        monkeypatch, "extract", "--shard-index", "3", "--num-shards", "20", "--output", "s.npz"
    )
    assert command == "extract"
    assert vars(args) == {
        "command": "extract",
        "data_dir": str(ROOT / "data"),
        "shard_index": 3,
        "num_shards": 20,
        "output": "s.npz",
        "batch_size": 16,
        "threads": 0,
        "include_flip": False,
        "quant_bits": 8,
        "quant_block_size": 128,
    }


def test_main_train_writes_the_model_and_record_the_app_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    from classify import MODEL_FILENAME

    command, args = _dispatch(monkeypatch, "train", "--shards-dir", "shards")
    assert command == "train"
    values = vars(args)
    # The model the app loads and the record eval_cifar_test.py looks for.
    assert values["output"] == str(ROOT / MODEL_FILENAME)
    assert values["provenance_out"] == str(ROOT / "results" / "provenance" / "train_run.json")
    # The validation split comes from the training set (AGENTS.md rule 8).
    assert values["val_size"] == 5000
    assert values["seed"] == 42


def test_main_needs_a_command(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["train_cifar10_dinov2.py"])
    with pytest.raises(SystemExit) as excinfo:
        trainer.main()
    assert excinfo.value.code == 2


def test_base_model_constants_match_the_recorded_training_run() -> None:
    import json

    record = json.loads((ROOT / "results" / "provenance" / "train_run.json").read_text(encoding="utf-8"))
    # AGENTS.md rule 9: the shipped model's provenance names the pinned base weights.
    assert record["script"] == "scripts/train_cifar10_dinov2.py"
    assert record["base_model"] == trainer.BASE_MODEL
    assert record["base_model_revision"] == trainer.BASE_MODEL_REVISION
    assert record["base_model_license"] == trainer.BASE_MODEL_LICENSE
    assert record["pretraining_data"] == trainer.PRETRAINING_DATA


def test_model_size_cap_stays_under_the_repository_limit() -> None:
    # AGENTS.md rule 14: no file over 100 MB and no Git LFS.
    assert trainer.MAX_MODEL_BYTES < 100_000_000
    assert (ROOT / "model_vit_cifar10.onnx").stat().st_size <= trainer.MAX_MODEL_BYTES

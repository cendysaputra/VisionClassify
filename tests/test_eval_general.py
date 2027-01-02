"""Unit tests for the General mode evaluation script's helpers (no download, no CLIP)."""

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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import eval_general as evaluator

import general
from general_labels import LABELS, NULL_PROMPTS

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



def _cifar100_folder(root: Path, names: list[str], fine_labels: list[int]) -> Path:
    folder = root / "cifar-100-python"
    folder.mkdir(parents=True)
    meta = {b"fine_label_names": [name.encode() for name in names]}
    (folder / "meta").write_bytes(pickle.dumps(meta))
    data = np.zeros((len(fine_labels), 3 * 32 * 32), dtype=np.uint8)
    data[:, 0] = np.arange(len(fine_labels))  # tells the images apart
    (folder / "test").write_bytes(pickle.dumps({b"data": data, b"fine_labels": fine_labels}))
    return folder


def test_load_overlapping_test_keeps_shared_classes_up_to_the_cap(tmp_path: Path) -> None:
    names = ["apple", "aquarium_fish", "house", "zzz_not_a_label"]
    fine = [0, 1, 2, 0, 3, 0, 2]
    _cifar100_folder(tmp_path, names, fine)
    images, targets, classes = evaluator.load_overlapping_test(tmp_path, per_class=2)
    # Image 5 is a third apple and goes over the cap; fish and class 3 are not labels.
    assert images[:, 0, 0, 0].tolist() == [0, 2, 3, 6]
    assert targets.tolist() == [_index("apple"), _index("house"), _index("apple"), _index("house")]
    assert classes == sorted([_index("apple"), _index("house")])


def test_ensure_cifar100_deletes_an_archive_with_the_wrong_checksum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tmp_path / "cifar-100-python.tar.gz"
    archive.write_bytes(b"bukan arsip")
    monkeypatch.setattr(evaluator.urllib.request, "urlretrieve", _no_download)
    with pytest.raises(RuntimeError, match="MD5 mismatch"):
        evaluator.ensure_cifar100(tmp_path)
    assert not archive.exists()


def test_ensure_cifar100_reuses_an_extracted_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = _cifar100_folder(tmp_path, ["apple"], [0])
    monkeypatch.setattr(evaluator.urllib.request, "urlretrieve", _no_download)
    assert evaluator.ensure_cifar100(tmp_path) == folder


def test_ensure_cifar100_downloads_checks_and_extracts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    built = _cifar100_folder(tmp_path / "built", ["apple"], [0])
    source = tmp_path / "source.tar.gz"
    with tarfile.open(source, "w:gz") as tar:
        for member in ("meta", "test"):
            payload = (built / member).read_bytes()
            info = tarfile.TarInfo(f"cifar-100-python/{member}")
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    calls: list[str] = []

    def fake_download(url: str, dest: Path) -> None:
        calls.append(url)
        Path(dest).write_bytes(source.read_bytes())

    root = tmp_path / "data"
    monkeypatch.setattr(evaluator, "CIFAR100_MD5", evaluator._md5(source))
    monkeypatch.setattr(evaluator.urllib.request, "urlretrieve", fake_download)
    folder = evaluator.ensure_cifar100(root)
    assert "Downloading CIFAR-100" in capsys.readouterr().out
    assert folder == root / "cifar-100-python"
    assert (folder / "meta").read_bytes() == (built / "meta").read_bytes()
    assert calls == [evaluator.CIFAR100_URL]


def _no_download(*args: object, **kwargs: object) -> Never:
    raise AssertionError("must not download")


class _Input:
    name = "pixel_values"


class _QueueSession:
    """Returns the next queued image embedding for each image in the batch."""

    def __init__(self, embeds: np.ndarray) -> None:
        self._embeds = list(embeds)
        self.batch_sizes: list[int] = []

    def get_inputs(self) -> list[_Input]:
        return [_Input()]

    def get_outputs(self) -> list[_Input]:
        return []

    def run(self, output_names: list[str] | None, input_feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        batch = input_feed["pixel_values"]
        self.batch_sizes.append(len(batch))
        return [np.stack([self._embeds.pop(0) for _ in range(len(batch))])]


def _pack(rows: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """One prompt per label; row i points along axis i of the 768-d space."""
    count = len(LABELS)
    if rows is None:
        rows = np.eye(count, general.EMBED_DIM, dtype=np.float32)
    return {
        "embeddings": rows,
        "label_index": np.arange(count, dtype=np.int32),
        "null_embeddings": np.zeros((len(NULL_PROMPTS), general.EMBED_DIM), np.float32),
    }


def _run_main(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    picks: list[str],
    *extra: str,
) -> tuple[Path, _QueueSession]:
    """Three images (house, rock, apple); the model's embedding for each points at `picks`."""
    targets = np.array([_index("house"), _index("rock"), _index("apple")], dtype=np.int64)
    images = np.zeros((len(targets), 32, 32, 3), dtype=np.uint8)
    embeds = np.zeros((len(picks), general.EMBED_DIM), dtype=np.float32)
    embeds[np.arange(len(picks)), [_index(key) for key in picks]] = 1.0
    session = _QueueSession(embeds)
    subset = sorted(targets.tolist())
    monkeypatch.setattr(evaluator, "ROOT", tmp_path)
    monkeypatch.setattr(evaluator, "load_overlapping_test", lambda root, per_class: (images, targets, subset))
    monkeypatch.setattr(evaluator.general, "load_backend", lambda: general.GeneralBackend(session, _pack()))
    monkeypatch.setattr(sys, "argv", ["eval_general.py", *extra])
    evaluator.main()
    return tmp_path / "results", session


def test_main_prints_the_three_scores_without_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    results, session = _run_main(tmp_path, monkeypatch, ["house", "rock", "cat"])
    out = capsys.readouterr().out
    assert "51-way Top-1 : 2/3 = 0.6667" in out
    assert "256-way Top-1: 2/3 = 0.6667" in out
    # One image per ONNX call, as the app runs it.
    assert session.batch_sizes == [1, 1, 1]
    assert not results.exists()


def test_main_write_results_records_the_scores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    results, _ = _run_main(tmp_path, monkeypatch, ["house", "rock", "cat"], "--write-results")
    metrics = json.loads((results / "general_metrics.json").read_text(encoding="utf-8"))
    assert metrics["images_evaluated"] == 3
    assert metrics["classes"] == 3
    assert metrics["total_labels"] == len(LABELS)
    assert metrics["subset_51_top1_accuracy"] == 0.6667
    assert metrics["all_256_top1_accuracy"] == 0.6667
    assert metrics["per_category_256_top1"] == {"Buildings": 1.0, "Food": 0.0, "Nature": 1.0}
    # The weights it describes are the ones the app downloads and checks.
    assert metrics["model_sha256"] == general.VISION_SHA256
    assert metrics["model_bytes"] == general.VISION_BYTES


def test_committed_general_metrics_have_the_fields_the_eval_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    results, _ = _run_main(tmp_path, monkeypatch, ["house", "rock", "apple"], "--write-results")
    written = json.loads((results / "general_metrics.json").read_text(encoding="utf-8"))
    committed = json.loads((ROOT / "results" / "general_metrics.json").read_text(encoding="utf-8"))
    assert set(committed) == set(written)
    # Fixed baselines are copied from earlier verify runs, not recomputed.
    assert committed["baseline_vit_b16"] == written["baseline_vit_b16"]
    assert committed["baseline_vit_b32"] == written["baseline_vit_b32"]


def test_main_refuses_to_record_results_for_another_pack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        _run_main(tmp_path, monkeypatch, [], "--embeddings", "lain.npz", "--write-results")
    assert excinfo.value.code == 2
    # general_metrics.json describes the committed pack only.
    assert "--write-results only records the committed embedding pack" in capsys.readouterr().err
    assert not (tmp_path / "results").exists()


def _save_pack(path: Path, rows: np.ndarray) -> Path:
    pack = _pack(rows)
    np.savez(
        path,
        embeddings=pack["embeddings"],
        label_index=pack["label_index"],
        null_embeddings=pack["null_embeddings"],
        keys=np.array(KEYS),
    )
    return path


def test_main_scores_the_pack_given_with_embeddings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # This pack swaps the house and apple prompts, so only the rock stays right.
    rows = np.eye(len(LABELS), general.EMBED_DIM, dtype=np.float32)
    rows[[_index("house"), _index("apple")]] = rows[[_index("apple"), _index("house")]]
    other = _save_pack(tmp_path / "lain.npz", rows)
    _run_main(tmp_path, monkeypatch, ["house", "rock", "apple"], "--embeddings", str(other))
    out = capsys.readouterr().out
    assert f"embeddings: {other}" in out
    assert "256-way Top-1: 1/3 = 0.3333" in out


def test_main_compares_packs_on_the_same_image_embeddings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = np.eye(len(LABELS), general.EMBED_DIM, dtype=np.float32)
    rows[[_index("house"), _index("apple")]] = rows[[_index("apple"), _index("house")]]
    swapped = _save_pack(tmp_path / "tukar.npz", rows)
    out = tmp_path / "banding" / "comparison.json"
    _, session = _run_main(
        tmp_path,
        monkeypatch,
        ["house", "rock", "apple"],
        "--compare",
        f"tukar={swapped}",
        "--comparison-out",
        str(out),
    )
    comparison = json.loads(out.read_text(encoding="utf-8"))
    assert comparison == {
        "images": 3,
        "batch_size": 1,
        # The swapped images tie with 254 other labels at 0, so they miss the top 5 too.
        "tukar": {"top1_256": 1, "top5_256": 1, "top1_51": 1},
    }
    # Both packs were scored from one pass over the images.
    assert session.batch_sizes == [1, 1, 1]


def test_main_rejects_a_compare_entry_without_a_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        _run_main(tmp_path, monkeypatch, [], "--compare", "tanpa_nama.npz")
    assert excinfo.value.code == 2
    assert "--compare entry must be NAME=PATH" in capsys.readouterr().err


def test_main_batches_images_when_asked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    results, session = _run_main(
        tmp_path, monkeypatch, ["house", "rock", "apple"], "--batch-size", "2", "--write-results"
    )
    assert session.batch_sizes == [2, 1]
    metrics = json.loads((results / "general_metrics.json").read_text(encoding="utf-8"))
    # The batch size is recorded because the INT8 model's output depends on it.
    assert metrics["batch_size"] == 2
    assert metrics["all_256_top1_accuracy"] == 1.0


def test_main_refuses_the_fixed_test_backend(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("GENERAL_MODEL_MOCK", "sure")

    def no_dataset(*args: object, **kwargs: object) -> Never:
        raise AssertionError("the dataset must not be downloaded for a fixed backend")

    monkeypatch.setattr(evaluator, "load_overlapping_test", no_dataset)
    monkeypatch.setattr(sys, "argv", ["eval_general.py", "--write-results"])
    with pytest.raises(SystemExit):
        evaluator.main()
    assert "GENERAL_MODEL_MOCK" in capsys.readouterr().err


@pytest.mark.parametrize("spec", ["tanpa_nama.npz", "=pack.npz", "nama="])
def test_main_rejects_a_bad_compare_entry_before_loading_anything(
    spec: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def must_not_run(*args: object, **kwargs: object) -> Never:
        raise AssertionError("must fail before loading data or the model")

    monkeypatch.setattr(evaluator, "load_overlapping_test", must_not_run)
    monkeypatch.setattr(evaluator.general, "load_backend", must_not_run)
    monkeypatch.setattr(sys, "argv", ["eval_general.py", "--compare", spec])
    with pytest.raises(SystemExit):
        evaluator.main()
    assert "--compare entry must be NAME=PATH" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--comparison-out", "banding.json"], "--comparison-out needs --compare"),
        (["--per-class", "0"], "must be 1 or more"),
        (["--batch-size", "0"], "must be 1 or more"),
    ],
)
def test_main_rejects_arguments_that_cannot_work_before_loading_anything(
    argv: list[str], message: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def must_not_run(*args: object, **kwargs: object) -> Never:
        raise AssertionError("must fail before loading data or the model")

    monkeypatch.setattr(evaluator, "load_overlapping_test", must_not_run)
    monkeypatch.setattr(evaluator.general, "load_backend", must_not_run)
    monkeypatch.setattr(sys, "argv", ["eval_general.py", *argv])
    with pytest.raises(SystemExit):
        evaluator.main()
    assert message in capsys.readouterr().err


def test_ensure_cifar100_reports_an_archive_without_the_test_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tmp_path / "cifar-100-python.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        info = tarfile.TarInfo("cifar-100-python/meta")
        info.size = 4
        tar.addfile(info, io.BytesIO(b"meta"))
    monkeypatch.setattr(evaluator, "CIFAR100_MD5", evaluator._md5(archive))
    monkeypatch.setattr(evaluator.urllib.request, "urlretrieve", _no_download)
    with pytest.raises(FileNotFoundError, match="test"):
        evaluator.ensure_cifar100(tmp_path)

"""The README must quote results/*.json exactly (AGENTS.md rule 6)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")


def _json(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))
    return data


def _percent(value: float) -> str:
    return f"{value * 100:.2f}%"


def test_readme_cifar_accuracy_matches_metrics() -> None:
    metrics = _json("metrics.json")
    policy = metrics["app_inference"]
    accuracy = _percent(metrics["test_accuracy"][policy])
    correct = metrics["test_correct"][policy]
    assert f"**{accuracy}** CIFAR 10 test accuracy" in README
    assert f"<b>{accuracy}</b> ({correct:,})" in README
    assert f"CIFAR%2010-{accuracy.replace('%', '%25')}" in README


def test_readme_general_accuracy_matches_metrics() -> None:
    metrics = _json("general_metrics.json")
    top1 = _percent(metrics["all_256_top1_accuracy"])
    subset = _percent(metrics["subset_51_top1_accuracy"])
    top5 = _percent(metrics["all_256_top5_accuracy"])
    assert f"**{top5}** Top 5 accuracy across **{metrics['total_labels']}**" in README
    assert f"General%20Top%205-{top5.replace('%', '%25')}" in README
    for value in (top1, subset, top5):
        assert f"<b>{value}</b>" in README
    assert f"{metrics['images_evaluated']:,} CIFAR 100 test images" in README
    per_class, remainder = divmod(metrics["images_evaluated"], metrics["classes"])
    assert remainder == 0
    assert f"({per_class} per class) from the {metrics['classes']} classes" in README
    assert f"appear in the {metrics['total_labels']} labels" in README


def test_readme_general_baseline_matches_metrics() -> None:
    baseline = _json("general_metrics.json")["baseline_vit_b16"]
    for key in ("all_256_top1_accuracy", "subset_51_top1_accuracy", "all_256_top5_accuracy"):
        assert f'<td align="left">{_percent(baseline[key])}</td>' in README


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_committed_model_matches_recorded_checksum() -> None:
    model = ROOT / "model_vit_cifar10.onnx"
    if not model.is_file():
        pytest.skip("model_vit_cifar10.onnx missing")
    digest = _sha256(model)
    recorded, name = (ROOT / "results" / "model_sha256.txt").read_text(encoding="utf-8").split()
    metrics = _json("metrics.json")
    assert name == model.name == metrics["model_file"]
    assert digest == recorded == metrics["model_sha256"]
    assert model.stat().st_size == metrics["model_bytes"]


def test_cifar_metrics_are_internally_consistent() -> None:
    metrics = _json("metrics.json")
    policy = metrics["app_inference"]
    matrix = metrics["confusion_matrix"]
    total = metrics["test_images"]
    assert len(matrix) == 10
    assert [len(row) for row in matrix] == [10] * 10
    assert sum(map(sum, matrix)) == total
    assert all(sum(row) == total // 10 for row in matrix)
    correct = sum(matrix[index][index] for index in range(10))
    assert correct == metrics["test_correct"][policy]
    assert metrics["test_accuracy"][policy] == pytest.approx(correct / total)
    for index, (name, value) in enumerate(metrics["per_class_test_accuracy"].items()):
        assert value == pytest.approx(matrix[index][index] / sum(matrix[index]))
        assert name == _class_names()[index]


def _class_names() -> tuple[str, ...]:
    from classify import CLASS_NAMES

    return CLASS_NAMES


def test_cifar_provenance_belongs_to_the_committed_model() -> None:
    metrics = _json("metrics.json")
    train = json.loads((ROOT / metrics["provenance"]).read_text(encoding="utf-8"))
    assert train["model_sha256"] == metrics["model_sha256"]
    # AGENTS.md rule 8: the test split never trains or selects the model.
    assert train["test_set_used_for_training"] is False
    assert train["test_set_used_for_selection"] is False
    assert metrics["test_set_used_for_training"] is False
    assert metrics["test_set_used_for_selection"] is False
    assert f"validation accuracy {_percent(train['best_val_accuracy'])}" in README
    assert f"{train['train_images']:,} training images" in README
    assert f"other {train['val_images']:,}" in README


def test_general_metrics_describe_the_pinned_clip_weights() -> None:
    import general
    from general_labels import LABELS

    metrics = _json("general_metrics.json")
    provenance = json.loads((ROOT / metrics["provenance"]).read_text(encoding="utf-8"))
    assert metrics["model_sha256"] == provenance["vision_sha256"] == general.VISION_SHA256
    assert metrics["model_bytes"] == provenance["vision_bytes"] == general.VISION_BYTES
    assert provenance["vision_url"] == general.VISION_URL
    # The pinned revision must appear in the download URL, not a moving branch.
    assert provenance["source_revision"] in general.VISION_URL
    assert metrics["total_labels"] == len(LABELS)


def test_label_embedding_builder_uses_the_recorded_text_model() -> None:
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    import build_general_embeddings as builder

    provenance = json.loads((ROOT / "results/provenance/general_model.json").read_text(encoding="utf-8"))
    # Text and vision encoders must come from the same pinned revision, or the label
    # embeddings would not live in the same space as the image embeddings.
    assert provenance["source_revision"] in builder.TEXT_URL
    assert provenance["text_url"] == builder.TEXT_URL
    assert provenance["text_sha256"] == builder.TEXT_SHA256
    assert provenance["tokenizer_url"] == builder.TOKENIZER_URL
    assert provenance["tokenizer_sha256"] == builder.TOKENIZER_SHA256


def test_readme_model_size_matches_the_committed_model() -> None:
    metrics = _json("metrics.json")
    megabytes = metrics["model_bytes"] / 1_000_000
    # The performance table; test_committed_model_matches_recorded_checksum ties model_bytes to the file.
    assert f"<b>{megabytes:.1f} MB (8-bit weights" in README


def test_readme_ensemble_comparison_matches_the_latest_run() -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_general_embeddings as builder

    comparison = _json("general_comparison.json")
    ensemble = comparison["built_ensemble_templates"]["top1_256"]
    single = comparison["built_single_templates"]["top1_256"]
    words = {5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}
    assert f"with a {words[len(builder.ENSEMBLE_TEMPLATES)]} template ensemble" in README
    direction = "slightly lower" if ensemble < single else "slightly higher"
    assert f"the ensemble scored {direction} ({ensemble:,} vs {single:,} for 256 label Top 1)" in README

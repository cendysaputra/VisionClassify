"""The README must quote results/*.json exactly (AGENTS.md rule 6)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")


def _json(name: str) -> dict:
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def _percent(value: float) -> str:
    return f"{value * 100:.2f}%"


def test_readme_cifar_accuracy_matches_metrics():
    metrics = _json("metrics.json")
    policy = metrics["app_inference"]
    accuracy = _percent(metrics["test_accuracy"][policy])
    correct = metrics["test_correct"][policy]
    assert f"**{accuracy}** CIFAR 10 test accuracy" in README
    assert f"<b>{accuracy}</b> ({correct:,})" in README
    assert f"CIFAR%2010-{accuracy.replace('%', '%25')}" in README


def test_readme_general_accuracy_matches_metrics():
    metrics = _json("general_metrics.json")
    top1 = _percent(metrics["all_256_top1_accuracy"])
    subset = _percent(metrics["subset_51_top1_accuracy"])
    top5 = _percent(metrics["all_256_top5_accuracy"])
    assert f"**{top5}** Top 5 accuracy across **{metrics['total_labels']}**" in README
    assert f"General%20Top%205-{top5.replace('%', '%25')}" in README
    for value in (top1, subset, top5):
        assert f"<b>{value}</b>" in README
    assert f"{metrics['images_evaluated']:,} CIFAR 100 test images" in README


def test_readme_general_baseline_matches_metrics():
    baseline = _json("general_metrics.json")["baseline_vit_b16"]
    for key in ("all_256_top1_accuracy", "subset_51_top1_accuracy", "all_256_top5_accuracy"):
        assert f'<td align="left">{_percent(baseline[key])}</td>' in README

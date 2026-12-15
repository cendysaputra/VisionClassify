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

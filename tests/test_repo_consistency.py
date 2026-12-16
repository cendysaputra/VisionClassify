"""Facts repeated across files must agree, so a change in one place cannot drift from the rest."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
PIN = re.compile(r"(?<![\w.-])([A-Za-z0-9_.-]+)==([0-9][\w.]*)")


def _read(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def _requirement_pins() -> dict[str, str]:
    pins: dict[str, str] = {}
    for name in ("requirements.txt", "requirements-dev.txt"):
        for line in _read(name).splitlines():
            match = PIN.fullmatch(line.strip())
            if match:
                pins[match.group(1).lower()] = match.group(2)
    return pins


def test_workflow_installs_use_the_pinned_requirement_versions() -> None:
    pins = _requirement_pins()
    assert {"numpy", "onnxruntime", "pillow", "pytest"} <= set(pins)
    mismatches = []
    for workflow in WORKFLOWS:
        for line in workflow.read_text(encoding="utf-8").splitlines():
            if "pip install" not in line:
                continue
            for package, version in PIN.findall(line):
                expected = pins.get(package.lower())
                if expected is not None and version != expected:
                    mismatches.append(f"{workflow.name}: {package}=={version}, requirements say {expected}")
    assert mismatches == []

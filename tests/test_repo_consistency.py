"""Facts repeated across files must agree, so a change in one place cannot drift from the rest."""

from __future__ import annotations

import ast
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


# The training workflow pins the versions of the run that built the shipped model, so a
# retrain reproduces it (comment in train-cifar10.yml, AGENTS.md rule 13). Those pins may
# lag behind requirements.txt on purpose; every other workflow must match it.
REBUILD_PINNED_WORKFLOWS = {"train-cifar10.yml"}


def test_workflow_installs_use_the_pinned_requirement_versions() -> None:
    pins = _requirement_pins()
    assert {"numpy", "onnxruntime", "pillow", "pytest"} <= set(pins)
    mismatches = []
    for workflow in WORKFLOWS:
        if workflow.name in REBUILD_PINNED_WORKFLOWS:
            continue
        for line in workflow.read_text(encoding="utf-8").splitlines():
            if "pip install" not in line:
                continue
            for package, version in PIN.findall(line):
                expected = pins.get(package.lower())
                if expected is not None and version != expected:
                    mismatches.append(f"{workflow.name}: {package}=={version}, requirements say {expected}")
    assert mismatches == []


def _workflow_paths(workflow: Path) -> tuple[str, set[str]]:
    """Workflow name and its push `paths`, without the workflow file itself."""
    text = workflow.read_text(encoding="utf-8")
    name = re.search(r"^name: (.+)$", text, re.MULTILINE)
    assert name is not None
    block = re.search(r"^    paths:\n((?:      - .+\n)+)", text, re.MULTILINE)
    paths = set() if block is None else {line.split("- ", 1)[1].strip() for line in block.group(1).splitlines()}
    paths.discard(f".github/workflows/{workflow.name}")
    return name.group(1).strip(), paths


def _contributing_table() -> dict[str, set[str]]:
    """Workflow name -> files in the CONTRIBUTING.md "Starts when you change" column."""
    rows: dict[str, set[str]] = {}
    for line in _read("CONTRIBUTING.md").splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) != 3 or cells[0] in ("Workflow", "---"):
            continue
        files = set(re.findall(r"`([^`]+)`", cells[1]))
        if "the ONNX model" in cells[1]:
            files.add("model_vit_cifar10.onnx")
        rows[cells[0]] = files
    return rows


def test_contributing_lists_what_starts_each_self_committing_workflow() -> None:
    table = _contributing_table()
    triggered = {}
    for workflow in WORKFLOWS:
        name, paths = _workflow_paths(workflow)
        if paths:
            triggered[name] = paths
    # The Tests workflow runs on every pull request and has no paths filter.
    assert "Tests" not in triggered
    assert table == triggered


def test_every_python_version_setting_agrees_with_runtime_txt() -> None:
    runtime = _read("runtime.txt").strip()
    assert runtime.startswith("python-")
    version = runtime.removeprefix("python-")
    for workflow in WORKFLOWS:
        for found in re.findall(r'python-version:\s*"?([0-9.]+)"?', workflow.read_text(encoding="utf-8")):
            assert found == version, workflow.name
    pyproject = _read("pyproject.toml")
    assert f'target-version = "py{version.replace(".", "")}"' in pyproject
    assert f'python_version = "{version}"' in pyproject
    assert f"Python-{version}-" in _read("README.md")
    assert f"Python {version}" in _read("CONTRIBUTING.md")


def test_readme_upload_limit_matches_the_streamlit_config() -> None:
    config = _read(".streamlit/config.toml")
    limit = re.search(r"^maxUploadSize = (\d+)$", config, re.MULTILINE)
    assert limit is not None
    assert f"The upload limit ({limit.group(1)} MB)" in _read("README.md")


def test_readme_streamlit_badge_matches_the_pin() -> None:
    major_minor = ".".join(_requirement_pins()["streamlit"].split(".")[:2])
    assert f"Streamlit-{major_minor}-" in _read("README.md")


def _module_constant(relative: str, name: str) -> object:
    """Read a literal module constant without importing the module (app.py starts Streamlit)."""
    tree = ast.parse(_read(relative))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found in {relative}")


def test_every_entry_point_accepts_the_same_image_types() -> None:
    upload_types = _module_constant("app.py", "UPLOAD_TYPES")
    formats = _module_constant("classify.py", "ALLOWED_FORMATS")
    suffixes = _module_constant("scripts/predict.py", "IMAGE_SUFFIXES")
    assert isinstance(upload_types, tuple)
    assert isinstance(suffixes, tuple)
    assert isinstance(formats, tuple)
    assert [f".{kind}" for kind in upload_types] == list(suffixes)
    # Pillow decodes .jpg and .jpeg as JPEG.
    assert {"JPEG" if kind in ("jpg", "jpeg") else kind.upper() for kind in upload_types} == set(formats)
    assert "JPG, PNG, or WEBP" in _read("README.md")


def test_readme_command_line_examples_are_valid_arguments() -> None:
    import shlex
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    import predict

    readme = _read("README.md")
    section = readme.split("## Command Line", 1)[1].split("## ", 1)[0]
    commands = [line.split("#", 1)[0] for line in section.splitlines() if line.startswith("python scripts/predict.py")]
    assert len(commands) >= 3
    parser = predict.build_parser()
    for command in commands:
        parser.parse_args(shlex.split(command)[2:])


def test_readme_label_count_matches_the_label_list() -> None:
    from general_labels import LABELS

    count = len(LABELS)
    readme = _read("README.md")
    assert f"Recognizes {count} everyday objects" in readme
    assert f"<b>General Mode</b> ({count} labels)" in readme
    assert f"also appear in the {count} labels" in readme
    assert f"{count} Label Top 1" in readme
    assert f"{count} Label Top 5" in readme


def test_rebuild_pinned_workflows_exist_and_explain_their_pins() -> None:
    for name in REBUILD_PINNED_WORKFLOWS:
        text = _read(f".github/workflows/{name}")
        assert "reproduces it" in text, f"{name} must say why its pins differ from requirements.txt"


def _script_constant(relative: str, name: str) -> str:
    """A string constant from a script, read without importing it."""
    tree = ast.parse(_read(relative))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            value = ast.literal_eval(node.value)
            assert isinstance(value, str)
            return value
    raise AssertionError(f"{name} not found in {relative}")


def test_every_cifar_archive_checksum_agrees_with_the_scripts() -> None:
    cifar10 = _script_constant("scripts/eval_cifar_test.py", "CIFAR_MD5")
    cifar100 = _script_constant("scripts/eval_general.py", "CIFAR100_MD5")
    assert _script_constant("scripts/train_cifar10.py", "CIFAR10_MD5") == cifar10
    expected = {"cifar-10-python.tar.gz": cifar10, "cifar-100-python.tar.gz": cifar100}
    checks = 0
    for workflow in WORKFLOWS:
        for digest, archive in re.findall(r'"([0-9a-f]{32})  data/([\w.-]+\.tar\.gz)"', workflow.read_text()):
            assert digest == expected[archive], f"{workflow.name}: {archive}"
            checks += 1
        for archive, digest in re.findall(r"key: (cifar-10(?:0)?-python)-([0-9a-f]{32})", workflow.read_text()):
            assert digest == expected[f"{archive}.tar.gz"], f"{workflow.name}: cache key"
    assert checks >= 4


def test_documented_limits_match_the_code() -> None:
    import classify
    import general
    import model_usage

    readme, security, architecture = _read("README.md"), _read("SECURITY.md"), _read("docs/ARCHITECTURE.md")
    pixels_in_millions = classify.MAX_IMAGE_PIXELS // 1_000_000
    assert f"above {pixels_in_millions} million pixels" in readme
    assert f"`MAX_IMAGE_PIXELS` ({pixels_in_millions} million)" in security
    side = f"{classify.DECODE_MAX_SIDE} px"
    assert side in security
    assert side in architecture
    megabytes = round(general.VISION_BYTES / 1_000_000)
    assert f"CLIP weights ({megabytes} MB)" in readme
    assert f"<b>{general.VISION_BYTES / 1_000_000:.1f} MB</b>" in readme
    minutes = int(model_usage.IDLE_SECONDS // 60)
    assert f"`IDLE_SECONDS` ({minutes} minutes)" in architecture


def _module_int(relative: str, name: str) -> int:
    """An integer constant from a module, read without importing it (app.py runs the page on import)."""
    for node in ast.parse(_read(relative)).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            value = ast.literal_eval(node.value)
            assert isinstance(value, int)
            return value
    raise AssertionError(f"{name} not found in {relative}")


def test_architecture_numbers_match_the_code() -> None:
    import classify
    import general_labels

    architecture = " ".join(_read("docs/ARCHITECTURE.md").split())
    entries = _module_int("app.py", "RESULT_CACHE_ENTRIES")
    assert f"at most the {entries} most recent (`RESULT_CACHE_ENTRIES`" in architecture
    assert f"the {classify.LOW_CONFIDENCE_THRESHOLD} low confidence threshold" in architecture
    assert f"The {len(general_labels.LABELS)} labels" in architecture
    assert f"center square, {classify.MODEL_INPUT_SIZE} px" in architecture


def test_documented_coverage_floor_matches_pyproject() -> None:
    import tomllib

    floor = tomllib.loads(_read("pyproject.toml"))["tool"]["coverage"]["report"]["fail_under"]
    assert f"fails below {floor}%" in _read("README.md")
    assert f"(fails below {floor}%)" in _read("CONTRIBUTING.md")


def _local_script_imports(relative: str) -> set[str]:
    """scripts/*.py files that a script imports, directly or through another script."""
    scripts = {path.stem: f"scripts/{path.name}" for path in (ROOT / "scripts").glob("*.py")}
    found: set[str] = set()
    pending = [relative]
    while pending:
        tree = ast.parse(_read(pending.pop()))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module]
            else:
                continue
            for name in names:
                path = scripts.get(name.split(".")[0])
                if path is not None and path not in found:
                    found.add(path)
                    pending.append(path)
    return found


def test_verify_workflows_start_when_a_script_they_import_changes() -> None:
    # eval_general.py and make_process_gif.py reuse eval_cifar_test.py's download and
    # loader; a change there changes their results, so it has to start them too.
    for workflow in WORKFLOWS:
        text = workflow.read_text(encoding="utf-8")
        name, paths = _workflow_paths(workflow)
        if name == "Train CIFAR-10 model":
            # Training replaces the shipped model, which only the owner decides, so only an
            # edit of train_cifar10_dinov2.py itself starts it (CONTRIBUTING.md).
            continue
        for script in sorted(set(re.findall(r"python (scripts/\w+\.py)", text))):
            missing = _local_script_imports(script) - paths
            assert not missing, f"{name} runs {script}, which imports {sorted(missing)}"

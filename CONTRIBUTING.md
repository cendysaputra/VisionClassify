# Contributing

Thanks for helping. The rules every change follows, for people and AI agents alike,
are in [AGENTS.md](AGENTS.md); this page is the practical how-to.

## Set up

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
```

Python 3.11 matches `runtime.txt` and CI.

## Before you push

```bash
pytest --cov     # unit, app and script tests, with coverage (fails below 99%)
ruff check .     # lint, same pinned version as CI
mypy             # types for the app, the tests and every script except train_cifar10_dinov2.py
```

`GENERAL_LIVE=1 pytest tests/test_general_live.py` downloads the 307 MB CLIP model once and
checks real photos in General mode. CI runs it in the **Verify General mode** workflow.

## Pull requests

- One topic per pull request (AGENTS.md rule 2), and say in the description what you could
  not check (rule 4).
- The Tests workflow must be green: `test`, `lint`, `typecheck` and `audit` (pip-audit on
  `requirements.txt`).
- Accuracy numbers in the README come only from `results/*.json`, which the verify workflows
  write. `tests/test_results.py` fails if the two disagree.
- Some facts live in more than one file: the table of workflows below, the Python version,
  the numpy/onnxruntime/pillow pins repeated in workflow `pip install` lines (except
  `train-cifar10.yml`, which keeps the versions that built the shipped model), and the
  README's upload limit, label count and command line examples. `tests/test_repo_consistency.py` fails
  when one copy changes without the others.
- App text shown to users is Indonesian (rule 16).

## Workflows that commit to your branch

Pushing to a branch other than `main` can start workflows that commit their results back to
that branch. Pull before you push again.

| Workflow | Starts when you change | Commits |
| --- | --- | --- |
| Verify model accuracy | `classify.py`, `scripts/eval_cifar_test.py`, the ONNX model | `results/metrics.json`, checksum, confusion matrix |
| Verify General mode | `general.py`, `general_labels.py`, `scripts/build_general_embeddings.py`, `scripts/eval_general.py`, `scripts/eval_cifar_test.py` (its download), `.gitignore` | label embeddings, `results/general_*.json` |
| Process GIF | `classify.py`, `scripts/make_process_gif.py`, `scripts/eval_cifar_test.py` (its test image loader), the ONNX model | `docs/process.gif` |
| Train CIFAR-10 model | `scripts/train_cifar10_dinov2.py` | a newly trained `model_vit_cifar10.onnx` |

Each workflow file also starts itself when edited. Training replaces the model, which only
the owner decides (AGENTS.md, last section), so do not touch `scripts/train_cifar10_dinov2.py`
as a side effect of another change.

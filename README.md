# VisionClassify

Lightweight Streamlit and ONNX Runtime web app with **98.57%** CIFAR 10 test accuracy and **91.31%** Top 5 accuracy across **256** general object labels. Both numbers are measured one image at a time, as the app runs.

![Python](https://img.shields.io/badge/Python-3.11-3776AB)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68-FF4B4B)
![ONNX Runtime](https://img.shields.io/badge/Runtime-ONNX-005CED)
![CIFAR 10](https://img.shields.io/badge/CIFAR%2010-98.57%25-2EA043)
![General Top 5](https://img.shields.io/badge/General%20Top%205-91.31%25-0969DA)
![License](https://img.shields.io/badge/License-MIT-blue)

![The CIFAR-10 process on a real test image: the 32×32 image is shown, resized to the 224×224 model input, a window map shows which parts of the image the model relies on, and the top-5 class bars grow](docs/process.gif)

## Overview

Upload any JPG, PNG, or WEBP photo to classify objects directly in your browser. Both inference modes run on a unified **ONNX Runtime** backend without TensorFlow for fast startup and low memory usage.

* **CIFAR 10 Mode**: Predicts 10 classic object categories using a **DINOv2-Reg ViT-B/14** model with a trained head, quantized to 8-bit weights and bundled in the repository.
* **General Mode**: Recognizes 256 everyday objects, places, animals, and scenes using zero shot **CLIP ViT-L/14** with automatic low confidence detection.

## Screenshots

<table>
  <tr>
    <td align="left" width="50%">
      <img src="results/screenshot_cifar10.png" alt="CIFAR 10 Mode" width="100%" /><br />
      <sub><b>CIFAR 10 Mode</b> (10 classes)</sub>
    </td>
    <td align="left" width="50%">
      <img src="results/screenshot_umum.png" alt="General Mode" width="100%" /><br />
      <sub><b>General Mode</b> (256 labels)</sub>
    </td>
  </tr>
</table>

## CIFAR 10 Mode Performance

<table>
  <thead>
    <tr>
      <th align="left">Metric</th>
      <th align="left">v7</th>
      <th align="left">v8 (Current)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left">Model</td>
      <td align="left">ViT Small/16 (224×224), third party fine tune</td>
      <td align="left"><b>DINOv2-Reg ViT-B/14 (224×224), frozen, with a head trained in this repository</b></td>
    </tr>
    <tr>
      <td align="left">Test Accuracy (10,000 images)</td>
      <td align="left">98.47% (9,847)</td>
      <td align="left"><b>98.57%</b> (9,857)</td>
    </tr>
    <tr>
      <td align="left">Model Size</td>
      <td align="left">22.4 MB (INT8 <code>.onnx</code>)</td>
      <td align="left"><b>98.9 MB (8-bit weights <code>.onnx</code>)</b></td>
    </tr>
    <tr>
      <td align="left">Runtime</td>
      <td align="left">ONNX Runtime</td>
      <td align="left"><b>ONNX Runtime</b></td>
    </tr>
  </tbody>
</table>

Both models start from weights pretrained on large image datasets; neither is trained from scratch on CIFAR 10.

![CIFAR 10 Confusion Matrix](results/confusion_matrix_tta.png)

**Source.** v8 is trained by `scripts/train_cifar10_dinov2.py` in the **Train CIFAR-10 model** workflow from [`facebook/dinov2-with-registers-base`](https://huggingface.co/facebook/dinov2-with-registers-base) (Apache 2.0, pinned revision), whose pretraining used no CIFAR 10 labels. The backbone stays frozen; a small head is trained on 45,000 training images and chosen on the other 5,000 (validation accuracy 98.80%). The 10,000 test images were not used for either ([`results/provenance/train_run.json`](results/provenance/train_run.json)). The ONNX file stores 8-bit weights.

The app classifies one image per call, and the accuracy above is measured the same way.

* Metrics: [`results/metrics.json`](results/metrics.json)
* Checksum: [`results/model_sha256.txt`](results/model_sha256.txt)
* Verify: `python scripts/eval_cifar_test.py`, or the **Verify model accuracy** workflow, which also checks with code independent of the app

## General Mode Performance

Zero shot CLIP ViT-L/14 (INT8 ONNX) on 1,530 CIFAR 100 test images (30 per class) from the 51 classes that also appear in the 256 labels. CIFAR 100 images are 32×32 and upscaled, so real photos behave differently.

<table>
  <thead>
    <tr>
      <th align="left">Metric</th>
      <th align="left">CLIP ViT B/16 (earlier)</th>
      <th align="left">CLIP ViT-L/14 (Current)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left">256 Label Top 1</td>
      <td align="left">61.70%</td>
      <td align="left"><b>72.68%</b></td>
    </tr>
    <tr>
      <td align="left">51 Class Top 1</td>
      <td align="left">73.92%</td>
      <td align="left"><b>86.47%</b></td>
    </tr>
    <tr>
      <td align="left">256 Label Top 5</td>
      <td align="left">83.99%</td>
      <td align="left"><b>91.31%</b></td>
    </tr>
    <tr>
      <td align="left">Vision Weights Size</td>
      <td align="left">87.5 MB</td>
      <td align="left"><b>307.0 MB</b> (downloaded once)</td>
    </tr>
  </tbody>
</table>

Both columns are measured one image at a time ([`results/general_metrics.json`](results/general_metrics.json)). INT8 scores moved by up to 14 images between GitHub runners, so differences below about one point are noise.

The label embeddings in `data/general_label_embeddings.npz` are built by `scripts/build_general_embeddings.py` from the prompts in `general_labels.py`, and the **Verify General mode** workflow commits whatever that script builds. Each verify run writes its comparison with a seven template ensemble to [`results/general_comparison.json`](results/general_comparison.json); in the latest run the ensemble scored slightly lower (1,104 vs 1,112 for 256 label Top 1).

* Metrics: [`results/general_metrics.json`](results/general_metrics.json)
* Verify: `python scripts/eval_general.py`, or the **Verify General mode** workflow

## Quickstart

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Run the checks with `pip install -r requirements-dev.txt && pytest --cov && ruff check . && mypy` (CI runs all three, plus `pip-audit` on `requirements.txt`). `--cov` prints which lines of the app modules, the CLI and the evaluation and embedding scripts no test reaches, and fails below 99%.

## Configuration

| Variable | Effect |
| --- | --- |
| `GENERAL_MODEL_CACHE` | Folder for the downloaded CLIP weights (307 MB). Defaults to `~/.cache/VisionClassify`. |
| `GENERAL_MODEL_MOCK` | `sure` or `unsure` makes General mode return a fixed answer without downloading anything; tests use it. Never set it on a deployed app. |
| `GENERAL_LIVE` | `1` runs `tests/test_general_live.py` against the real CLIP model. |

The upload limit (5 MB) and theme live in `.streamlit/config.toml`.

## Troubleshooting

* **General mode cannot download the model**: the app needs to reach `huggingface.co` the first time. After one successful download the weights load from the cache folder above.
* **"Berkas model umum tidak utuh"**: the download finished but its SHA-256 did not match, usually because it was cut off. The partial file is deleted; reload the page to try again.
* **General mode gives the same answer for every photo**: `GENERAL_MODEL_MOCK` is set in the environment; unset it.
* **"Berkas label mode Umum tidak ditemukan"**: `data/general_label_embeddings.npz` is missing from the deploy. It is checked before the model download, so this appears at once.
* **An upload is rejected as unreadable**: only real JPEG, PNG and WEBP files are opened, whatever their extension, and images above 40 million pixels are refused before decoding.

## Command Line

`scripts/predict.py` runs the same models on files or folders without opening the app:

```bash
python scripts/predict.py photo.jpg other.png      # CIFAR 10, one line per file
python scripts/predict.py --top 3 photos/           # every JPG/PNG/WEBP in a folder, not subfolders
python scripts/predict.py --mode umum --json cat.jpg  # General mode, JSON output
```

Files are decoded exactly like uploads. Hidden files in a folder (such as the `._photo.jpg` files macOS leaves behind) are skipped. Unreadable files are reported on stderr and make the command exit with status 1; the other files are still classified. If the model itself cannot be loaded (for example the Umum download fails), the reason is printed and the exit status is 2.

## Contributing

AI coding agents and people alike: read [AGENTS.md](AGENTS.md) first. Changes go through pull requests, and accuracy numbers come from the verify workflows.

* [CONTRIBUTING.md](CONTRIBUTING.md): setup, checks, and which files start which workflow
* [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): how an upload reaches each model and where results come from
* [SECURITY.md](SECURITY.md): how to report a security problem

## License

Released under the [MIT License](LICENSE). The CIFAR 10 model weights are Apache 2.0 (see Source above); the CLIP weights (MIT) are downloaded at runtime from [`Xenova/clip-vit-large-patch14`](https://huggingface.co/Xenova/clip-vit-large-patch14).

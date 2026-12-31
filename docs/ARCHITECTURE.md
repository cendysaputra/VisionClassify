# Architecture

VisionClassify is one Streamlit page with two classifiers behind it. Both run on ONNX Runtime
on the CPU, and both receive images from the same decoder.

```
upload or file ──► classify.load_image ──► CIFAR 10 mode: classify.CifarBackend
                   (JPEG/PNG/WEBP only,         DINOv2 ViT-B/14, 8-bit, in the repo
                    max 1024 px side)      └► General mode: general.GeneralBackend
                                                CLIP ViT-L/14 image encoder, INT8,
                                                downloaded once, scored against
                                                data/general_label_embeddings.npz
```

## Modules

| File | Role |
| --- | --- |
| `app.py` | Streamlit page: mode switch, uploader, caching, error messages. The loaded models are shared by every visitor of the server. |
| `model_usage.py` | When each model was last used by any visitor. `app.py` releases a model only after nobody used it for `IDLE_SECONDS` (5 minutes), so one visitor switching modes does not unload it for the others. |
| `ui.py` | HTML for result cards, probability bars and rankings, kept free of Streamlit so it can be tested directly. |
| `classify.py` | Image decoding shared by both modes, CIFAR 10 preprocessing (center square, 224 px), the ONNX session and the 0.5 low confidence threshold. |
| `general.py` | CLIP download and SHA-256 check, embedding pack loading, cosine scoring, and the "unsure" rule (best label too close to the null prompts or to the runner up). |
| `general_labels.py` | The 256 labels with Indonesian names, English names and prompts. |
| `scripts/predict.py` | Command line front end over the same backends. |

The other scripts are not part of the app; the workflows run them.

| Script | Does |
| --- | --- |
| `scripts/eval_cifar_test.py` | Measures the CIFAR 10 model on the 10,000 test images and writes `results/metrics.json`. |
| `scripts/eval_general.py` | Measures General mode on CIFAR 100 images whose class is a label and writes `results/general_*.json`. |
| `scripts/build_general_embeddings.py` | Builds `data/general_label_embeddings.npz` from the prompts in `general_labels.py`. |
| `scripts/make_process_gif.py` | Draws `docs/process.gif` for the README from one test image. |
| `scripts/train_cifar10_dinov2.py` | Trains the shipped CIFAR 10 model on DINOv2 features (owner only, see CONTRIBUTING.md). |
| `scripts/train_cifar10.py` | Older ViT-Small fine-tuning script; no workflow runs it. |

## Where the numbers come from

Every accuracy figure in the README is copied from a JSON file in `results/`, and
`tests/test_results.py` fails when they drift apart.

| File | Written by |
| --- | --- |
| `results/metrics.json`, `results/model_sha256.txt`, confusion matrix | `scripts/eval_cifar_test.py` in the Verify model accuracy workflow |
| `results/general_metrics.json`, `results/general_comparison.json` | `scripts/eval_general.py` in the Verify General mode workflow |
| `results/provenance/train_run.json` | `scripts/train_cifar10_dinov2.py` in the Train CIFAR-10 model workflow |
| `data/general_label_embeddings.npz` | `scripts/build_general_embeddings.py` in the Verify General mode workflow |

The workflows run on branches other than `main` and commit these files back to the branch, so
a pull request always carries the results of its own code. CONTRIBUTING.md lists which files
start which workflow.

## Memory

Streamlit Community Cloud gives the app about 1 GB. Decoding is capped at 1024 px (JPEG decodes
at reduced scale directly, and a large PNG or WEBP is reduced right after decoding), the General
model is only downloaded when that mode is first used, and a model nobody used for five minutes
is released (`model_usage.IDLE_SECONDS`), so both sessions are only loaded together while
visitors use both modes. Results are cached per upload so a rerun does not
predict again, but each mode keeps at most the 64 most recent (`RESULT_CACHE_ENTRIES` in
`app.py`), so the cache cannot grow with every image a shared server receives.

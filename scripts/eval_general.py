"""Measure General mode zero-shot on CIFAR-100 test images whose class is also a label.

Not part of the Streamlit runtime; downloads the 307 MB CLIP model like the app:

    python scripts/eval_general.py                  # print the three scores
    python scripts/eval_general.py --write-results  # also update results/general_metrics.json

Up to --per-class images of each of the 51 CIFAR-100 classes that match a label are
scored against all 256 labels (Top 1 and Top 5) and against the 51 matching labels only.
Image embeddings are computed once, so --compare can score other label packs on exactly
the same images. The Verify General mode workflow runs this, and the README quotes the
JSON it writes (AGENTS.md rule 6).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import tarfile
from pathlib import Path
from typing import TypedDict

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import general
from general_labels import LABELS

sys.path.insert(0, str(ROOT / "scripts"))
# Same stall-safe download as the CIFAR-10 evaluation.
from eval_cifar_test import download

CIFAR100_URL = "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"
# Published checksum of the archive above.
CIFAR100_MD5 = "eb9058c3a382ffc7106e4002c42a8d85"
CATEGORY_EN = {
    "orang": "People",
    "bangunan": "Buildings",
    "alam": "Nature",
    "hewan": "Animals",
    "makanan": "Food",
    "kendaraan": "Vehicles",
    "benda": "Objects",
    "pakaian": "Clothing",
    "tempat": "Places",
}


def _md5(path: Path) -> str:
    """MD5 of the downloaded archive, compared with the published CIFAR100_MD5."""
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_cifar100(root: Path) -> Path:
    """The extracted cifar-100-python folder, downloading and checking the archive if needed."""
    folder = root / "cifar-100-python"
    if (folder / "test").is_file() and (folder / "meta").is_file():
        return folder
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "cifar-100-python.tar.gz"
    if not archive.is_file():
        # About 160 MB; say so, or the run looks stuck before the first score line.
        print(f"Downloading CIFAR-100 from {CIFAR100_URL}", flush=True)
        download(CIFAR100_URL, archive)
    actual_md5 = _md5(archive)
    if actual_md5 != CIFAR100_MD5:
        archive.unlink()
        raise RuntimeError(f"CIFAR-100 archive MD5 mismatch: {actual_md5} != {CIFAR100_MD5}")
    with tarfile.open(archive) as tar:
        # The "data" filter refuses absolute paths, ".." and links that leave root.
        tar.extractall(root, filter="data")
    for member in ("test", "meta"):
        # A wrong archive that still matches the MD5 is unlikely, but a missing file
        # should fail here with its name rather than later as a pickle error.
        if not (folder / member).is_file():
            raise FileNotFoundError(folder / member)
    return folder


def load_overlapping_test(root: Path, per_class: int) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """CIFAR-100 test images whose fine class name is also a label key.

    Returns the images, their label indices, and the sorted indices of those labels
    (the 51-label subset). The first per_class images of each class are kept, in file
    order, so every run scores the same images.
    """
    folder = ensure_cifar100(root)
    with (folder / "meta").open("rb") as handle:
        meta = pickle.load(handle, encoding="bytes")
    names = [item.decode() for item in meta[b"fine_label_names"]]
    key_to_idx = {label.key: index for index, label in enumerate(LABELS)}
    mapping = {ci: key_to_idx[name] for ci, name in enumerate(names) if name in key_to_idx}

    with (folder / "test").open("rb") as handle:
        entry = pickle.load(handle, encoding="bytes")
    raw_images = entry[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    raw_labels = np.asarray(entry[b"fine_labels"], dtype=np.int64)

    images, targets = [], []
    counts: dict[int, int] = {}
    for image, class_id in zip(raw_images, raw_labels, strict=True):
        cid = int(class_id)
        if cid not in mapping or counts.get(cid, 0) >= per_class:
            continue
        counts[cid] = counts.get(cid, 0) + 1
        images.append(image)
        targets.append(mapping[cid])
    return np.asarray(images), np.asarray(targets, dtype=np.int64), sorted(mapping.values())


class PackScore(TypedDict):
    """Correct counts out of the evaluated images, and per-category accuracy."""

    top1_256: int
    top5_256: int
    top1_51: int
    per_category_top1: dict[str, float]
    per_category_top5: dict[str, float]


def _score_pack(
    image_embeds: np.ndarray,
    targets: np.ndarray,
    subset_mask: np.ndarray,
    prompts: np.ndarray,
    label_index: np.ndarray,
) -> PackScore:
    """Score one embedding pack against precomputed unit image embeddings."""
    top1_256 = 0
    top5_256 = 0
    top1_subset = 0
    cat_total: dict[str, int] = {}
    cat_top1: dict[str, int] = {}
    cat_top5: dict[str, int] = {}
    for emb, target in zip(image_embeds, targets, strict=True):
        t = int(target)
        sims = prompts @ emb
        scores = np.full(len(LABELS), -np.inf, dtype=np.float32)
        np.maximum.at(scores, label_index, sims)
        order = np.argsort(-scores)
        cat = CATEGORY_EN[LABELS[t].category]
        cat_total[cat] = cat_total.get(cat, 0) + 1
        if int(order[0]) == t:
            top1_256 += 1
            cat_top1[cat] = cat_top1.get(cat, 0) + 1
        if t in order[:5]:
            top5_256 += 1
            cat_top5[cat] = cat_top5.get(cat, 0) + 1
        if int(np.argmax(np.where(subset_mask, scores, -np.inf))) == t:
            top1_subset += 1
    return {
        "top1_256": top1_256,
        "top5_256": top5_256,
        "top1_51": top1_subset,
        "per_category_top1": {k: round(cat_top1.get(k, 0) / v, 4) for k, v in sorted(cat_total.items())},
        "per_category_top5": {k: round(cat_top5.get(k, 0) / v, 4) for k, v in sorted(cat_total.items())},
    }


def main() -> None:
    """Print the three General mode scores; optionally compare packs and write the JSON results."""
    parser = argparse.ArgumentParser(description="Measure General mode zero-shot on CIFAR-100.")
    parser.add_argument(
        "--data-dir", default=str(ROOT / "data"), help="Where the CIFAR-100 archive is downloaded and extracted."
    )
    parser.add_argument(
        "--per-class", type=int, default=30, help="Test images per matching CIFAR-100 class (default 30)."
    )
    # Batch size 1 like the app: the INT8 vision model quantizes per batch.
    parser.add_argument("--batch-size", type=int, default=1, help="Images per vision model run (default 1).")
    parser.add_argument(
        "--embeddings",
        default=None,
        help="Score another label embedding pack instead of the committed one.",
    )
    parser.add_argument(
        "--compare",
        nargs="+",
        default=None,
        metavar="NAME=PATH",
        help="Additional label packs to score on the same freshly computed batch-1 image embeddings.",
    )
    parser.add_argument(
        "--comparison-out",
        default=None,
        help="Write comparison JSON for --compare packs.",
    )
    parser.add_argument(
        "--write-results", action="store_true", help="Write results/general_metrics.json for the committed pack."
    )
    args = parser.parse_args()
    if args.embeddings and args.write_results:
        parser.error("--write-results only records the committed embedding pack")
    if args.comparison_out and not args.compare:
        # Without packs to compare there is nothing to write; say so instead of
        # finishing a full run and leaving the file missing.
        parser.error("--comparison-out needs --compare")
    if args.per_class < 1 or args.batch_size < 1:
        parser.error("--per-class and --batch-size must be 1 or more")
    # Checked before anything is downloaded, so a typo does not cost a 160 MB dataset
    # and a 307 MB model download first.
    compare_specs: list[tuple[str, str]] = []
    for spec in args.compare or ():
        name, sep, raw_path = spec.partition("=")
        if not sep or not name or not raw_path:
            parser.error(f"--compare entry must be NAME=PATH, got {spec!r}")
        compare_specs.append((name, raw_path))

    backend = general.load_backend()
    if not isinstance(backend, general.GeneralBackend):
        # GENERAL_MODEL_MOCK swaps in a fixed answer for the app tests; scoring it would
        # record made-up accuracy, so refuse before the dataset is downloaded.
        parser.error("GENERAL_MODEL_MOCK is set; unset it to evaluate the real CLIP model")
    images, targets, subset_indices = load_overlapping_test(Path(args.data_dir), args.per_class)
    if args.embeddings:
        pack = general.load_embedding_pack(Path(args.embeddings))
        prompts = general._unit_rows(pack["embeddings"])
        label_index = pack["label_index"]
        print(f"embeddings: {args.embeddings}")
    else:
        prompts = general._unit_rows(backend.prompt_embeds)
        label_index = backend.prompt_labels

    compare_packs: list[tuple[str, np.ndarray, np.ndarray]] = []
    if compare_specs:
        for name, raw_path in compare_specs:
            other = general.load_embedding_pack(Path(raw_path))
            compare_packs.append(
                (name, general._unit_rows(other["embeddings"]), other["label_index"])
            )

    subset_mask = np.zeros(len(LABELS), dtype=bool)
    subset_mask[subset_indices] = True

    total = len(images)
    # Compute image embeddings once at batch_size=1 so comparing multiple prompt packs
    # does not multiply ONNX vision passes in CI while preserving exact app inference.
    embed_chunks: list[np.ndarray] = []
    for start in range(0, total, args.batch_size):
        chunk = images[start : start + args.batch_size]
        batch = np.concatenate(
            [general.preprocess_general(Image.fromarray(img)) for img in chunk],
            axis=0,
        )
        embs = general._unit_rows(backend.embed_batch(batch))
        embed_chunks.append(embs)
        done = min(start + args.batch_size, total)
        if done % 320 < args.batch_size or done == total:
            print(f"[general] {done}/{total}", flush=True)

    image_embeds = np.concatenate(embed_chunks, axis=0)
    primary = _score_pack(image_embeds, targets, subset_mask, prompts, label_index)
    top1_subset = primary["top1_51"]
    top1_256 = primary["top1_256"]
    top5_256 = primary["top5_256"]

    print(f"51-way Top-1 : {top1_subset}/{total} = {top1_subset/total:.4f}")
    print(f"256-way Top-1: {top1_256}/{total} = {top1_256/total:.4f}")
    print(f"256-way Top-5: {top5_256}/{total} = {top5_256/total:.4f}")

    if compare_packs:
        comparison: dict[str, object] = {"images": total, "batch_size": args.batch_size}
        for name, other_prompts, other_index in compare_packs:
            res = _score_pack(image_embeds, targets, subset_mask, other_prompts, other_index)
            comparison[name] = {
                "top1_256": res["top1_256"],
                "top5_256": res["top5_256"],
                "top1_51": res["top1_51"],
            }
            print(
                f"[{name}] 51-way Top-1: {res['top1_51']}/{total} | "
                f"256-way Top-1: {res['top1_256']}/{total} | "
                f"256-way Top-5: {res['top5_256']}/{total}"
            )
        if args.comparison_out:
            comp_path = Path(args.comparison_out)
            comp_path.parent.mkdir(parents=True, exist_ok=True)
            comp_path.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
            print(f"wrote {comp_path}")

    if not args.write_results:
        return

    payload = {
        "benchmark": "CIFAR-100 overlapping everyday classes (zero-shot)",
        "classes": len(subset_indices),
        "total_labels": len(LABELS),
        "images_evaluated": total,
        "batch_size": args.batch_size,
        "model_architecture": "CLIP ViT-L/14 (INT8 ONNX)",
        "source_model": "Xenova/clip-vit-large-patch14",
        "provenance": "results/provenance/general_model.json",
        "model_sha256": general.VISION_SHA256,
        "model_bytes": general.VISION_BYTES,
        "subset_51_top1_accuracy": round(top1_subset / total, 4),
        "all_256_top1_accuracy": round(top1_256 / total, 4),
        "all_256_top5_accuracy": round(top5_256 / total, 4),
        "per_category_256_top1": primary["per_category_top1"],
        "per_category_256_top5": primary["per_category_top5"],
        "baseline_vit_b16": {
            "model_architecture": "CLIP ViT-B/16 (INT8 ONNX)",
            "model_bytes": 87461602,
            "subset_51_top1_accuracy": 0.7392,
            "all_256_top1_accuracy": 0.617,
            "all_256_top5_accuracy": 0.8399,
        },
        "baseline_vit_b32": {
            "model_architecture": "CLIP ViT-B/32 (INT8 ONNX)",
            "model_bytes": 89117001,
            "subset_51_top1_accuracy": 0.7092,
            "all_256_top1_accuracy": 0.5503,
            "all_256_top5_accuracy": 0.817,
        },
    }
    out = ROOT / "results" / "general_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

"""Rebuild General mode label embeddings.

Not part of the Streamlit runtime. Needs onnxruntime, tokenizers and numpy:

    pip install onnxruntime tokenizers numpy
    python scripts/build_general_embeddings.py

The CLIP ViT-L/14 text encoder and tokenizer are downloaded from a pinned
Hugging Face revision (the same revision as the vision encoder in general.py),
so the output only changes when general_labels.py or this script changes.
CLIP_TEXT_ONNX and CLIP_TOKENIZER may point to local copies instead; those are
not checked against the pinned SHA-256, which is printed for comparison.

One embedding row is written per prompt in general_labels.prompt_texts(), so
the row layout always matches the code. With --templates ensemble, a label
without hand-written prompts gets the mean of several template sentences in
its single row (prompt ensembling, Radford et al. 2021). Hand-written prompts
are embedded as written. The committed pack uses --templates single; the
ensemble scored within noise of it on scripts/eval_general.py and adds 1,488
sentences (results/general_comparison.json).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any, Protocol

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# The same a/an rule as the default prompts, so ensemble sentences never disagree with them.
from general_labels import LABELS, NULL_PROMPTS, GeneralLabel, _article, prompt_texts

# Same repository and revision as general.VISION_URL.
_REVISION_URL = (
    "https://huggingface.co/Xenova/clip-vit-large-patch14/resolve/"
    "c307790166907339eed5a9a53a249af534102536/"
)
TEXT_URL = _REVISION_URL + "onnx/text_model_quantized.onnx"
TEXT_SHA256 = "6d31c7a212681c3918d78193b6b4f98c70fe540577f9a0a57fe7ba8c7439244c"
TOKENIZER_URL = _REVISION_URL + "tokenizer.json"
TOKENIZER_SHA256 = "72ed5c96db5729294468543e4bc75fce14ca63f58e37300290189ba1c1e52b85"
CONTEXT_LENGTH = 77
PAD_ID = 49407
EMBED_DIM = 768
OUTPUT = ROOT / "data" / "general_label_embeddings.npz"

# Templates for labels without hand-written prompts. {a} is "a" or "an".
ENSEMBLE_TEMPLATES: tuple[str, ...] = (
    "a photo of {a} {name}.",
    "a photo of the {name}.",
    "a close-up photo of {a} {name}.",
    "a bright photo of {a} {name}.",
    "a cropped photo of {a} {name}.",
    "a good photo of {a} {name}.",
    "a low resolution photo of {a} {name}.",
)


def _sha256(path: Path) -> str:
    """SHA-256 of a downloaded file, compared with the pinned TEXT_SHA256 or TOKENIZER_SHA256."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cache_file(env_name: str, url: str, filename: str, expected_sha256: str | None = None) -> Path:
    """Download once into the cache and verify SHA-256 against the pinned revision."""
    override = os.environ.get(env_name)
    if override:
        local = Path(override).expanduser()
        # Fail here with the variable's name; otherwise onnxruntime or tokenizers stop
        # later with an error that does not say which setting was wrong.
        if not local.is_file():
            raise SystemExit(f"{env_name} points to a missing file: {local}")
        return local
    cache = Path(os.environ.get("GENERAL_MODEL_CACHE", Path.home() / ".cache" / "VisionClassify")).expanduser()
    path = cache / filename
    if path.is_file() and (expected_sha256 is None or _sha256(path) == expected_sha256):
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "VisionClassify/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=180) as response, temporary.open("wb") as handle:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
        if expected_sha256 is not None and _sha256(temporary) != expected_sha256:
            raise SystemExit(f"SHA-256 mismatch for {filename}")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def row_sentences(label: GeneralLabel, templates: str) -> list[tuple[str, ...]]:
    """Sentences averaged into each embedding row, one group per prompt_texts() row."""
    rows = prompt_texts(label)
    if label.prompts or templates == "single":
        return [(text,) for text in rows]
    article = _article(label.name_en)
    return [tuple(t.format(a=article, name=label.name_en) for t in ENSEMBLE_TEMPLATES)]


class _Encoding(Protocol):
    @property
    def ids(self) -> list[int]: ...


class TextSession(Protocol):
    """The part of onnxruntime.InferenceSession this script uses."""

    def run(self, output_names: list[str], input_feed: dict[str, np.ndarray], /) -> list[Any]: ...


class TextTokenizer(Protocol):
    """The part of tokenizers.Tokenizer this script uses, so tests can pass a fake."""

    def encode(self, sequence: str, /) -> _Encoding: ...


def _encode(tokenizer: TextTokenizer, prompts: list[str]) -> np.ndarray:
    """Token ids, one row of exactly CONTEXT_LENGTH per prompt; any other length stops the build."""
    rows = []
    for prompt in prompts:
        ids = tokenizer.encode(prompt).ids
        if len(ids) != CONTEXT_LENGTH:
            raise SystemExit(f"Token length is not {CONTEXT_LENGTH}: {prompt}")
        rows.append(ids)
    return np.asarray(rows, dtype=np.int64)


def _unit(vectors: np.ndarray) -> np.ndarray:
    """L2-normalised rows; an empty embedding stops the build instead of writing NaNs."""
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if np.any(norms < 1e-6):
        raise SystemExit("Empty text embedding")
    unit: np.ndarray = vectors / norms
    return unit


def _embed(session: TextSession, tokenizer: TextTokenizer, prompts: list[str], batch: int = 64) -> np.ndarray:
    """Unit text embeddings for the prompts, run through the encoder 64 at a time."""
    parts = []
    for start in range(0, len(prompts), batch):
        ids = _encode(tokenizer, prompts[start : start + batch])
        output = session.run(["text_embeds"], {"input_ids": ids})[0]
        parts.append(np.asarray(output, dtype=np.float32))
    return _unit(np.concatenate(parts, axis=0))


def main() -> None:
    """Embed every label's sentences and the null prompts, and write the .npz pack."""
    parser = argparse.ArgumentParser(description="Rebuild the General mode label embedding pack.")
    parser.add_argument(
        "--templates",
        choices=("single", "ensemble"),
        default="single",
        help="single: one sentence per prompt (the committed pack). ensemble: mean of ENSEMBLE_TEMPLATES.",
    )
    parser.add_argument(
        "--output", default=str(OUTPUT), help="Where to write the .npz pack (default: the committed one)."
    )
    args = parser.parse_args()

    import onnxruntime as ort
    from tokenizers import Tokenizer

    text_path = _cache_file(
        "CLIP_TEXT_ONNX", TEXT_URL, "clip-vit-l14-text-int8.onnx", TEXT_SHA256
    )
    tokenizer_path = _cache_file(
        "CLIP_TOKENIZER", TOKENIZER_URL, "clip-vit-l14-tokenizer.json", TOKENIZER_SHA256
    )
    print(f"text model sha256: {_sha256(text_path)}")
    print(f"tokenizer sha256: {_sha256(tokenizer_path)}")

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.enable_truncation(max_length=CONTEXT_LENGTH)
    tokenizer.enable_padding(length=CONTEXT_LENGTH, pad_id=PAD_ID)
    options = ort.SessionOptions()
    options.log_severity_level = 3
    session = ort.InferenceSession(
        str(text_path), sess_options=options, providers=["CPUExecutionProvider"]
    )

    groups: list[tuple[str, ...]] = []
    label_index: list[int] = []
    for index, label in enumerate(LABELS):
        for group in row_sentences(label, args.templates):
            groups.append(group)
            label_index.append(index)
    flat = [sentence for group in groups for sentence in group]
    flat_embeds = _embed(session, tokenizer, flat)
    rows, start = [], 0
    for group in groups:
        rows.append(flat_embeds[start : start + len(group)].mean(axis=0))
        start += len(group)
    embeddings = _unit(np.stack(rows)).astype(np.float32)
    null_embeddings = _embed(session, tokenizer, list(NULL_PROMPTS))
    if embeddings.shape[1] != EMBED_DIM:
        raise SystemExit(f"Unexpected embedding size {embeddings.shape[1]}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output,
        embeddings=embeddings,
        label_index=np.asarray(label_index, dtype=np.int32),
        null_embeddings=null_embeddings,
        keys=np.asarray([label.key for label in LABELS]),
    )
    print(
        f"wrote {output} ({embeddings.shape[0]} rows from {len(flat)} sentences, "
        f"{len(LABELS)} labels, templates={args.templates})"
    )


if __name__ == "__main__":
    main()

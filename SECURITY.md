# Security

## Reporting a problem

Private vulnerability reporting is not enabled on this repository yet, so please do not put
exploit details in a public issue. Open an issue that only says you have a security report and
asks for a private way to send it, and the maintainer will reply there.

## What the app trusts

- **Uploads** are decoded with Pillow, and only as JPEG, PNG or WEBP, whatever the file name
  says. `classify.load_image` reads the size from the header and refuses images above
  `MAX_IMAGE_PIXELS` (40 million) before decoding, then shrinks every image to at most
  1024 px before any model sees it. JPEG is decoded at reduced scale directly; a large PNG or
  WEBP is reduced right after decoding, before any further copy is made. Streamlit
  caps uploads at 5 MB (`.streamlit/config.toml`).
- **The CIFAR 10 model** ships in the repository. Its SHA-256 is recorded in
  `results/model_sha256.txt`, and the Tests workflow fails when the file no longer matches it
  (`tests/test_results.py`); only a Verify model accuracy run records a new checksum, together
  with the accuracy it measured.
- **The CLIP model** for General mode is downloaded from Hugging Face at a pinned revision. The
  app checks its SHA-256 (`general.VISION_SHA256`) before loading it and deletes a partial or
  mismatched download. After a file passes, its size and modification time are written next to
  it (`*.verified`), so the same file is not hashed again on every reload; a file that changed
  in any way is hashed again.
- **Datasets** used by the training and evaluation scripts (CIFAR-10, CIFAR-100) are checked
  against their published MD5 and extracted with tarfile's `data` filter, which refuses
  entries that would land outside the data folder. The CLIP text model and tokenizer used to
  build label embeddings are checked against pinned SHA-256 values, unless `CLIP_TEXT_ONNX` or
  `CLIP_TOKENIZER` points to a local copy: that file is used as is, and the script prints its
  SHA-256 so it can be compared by hand.
- **Environment variables** change what the app trusts. `GENERAL_MODEL_CACHE` decides where
  the CLIP weights are read from; a file there is only used once it passed the SHA-256 check
  described above. `GENERAL_MODEL_MOCK` makes General mode answer every photo with a fixed
  label and is for tests only: never set it on a deployed app. `scripts/eval_general.py`
  refuses to run while it is set.
- **Dependencies** are pinned in `requirements.txt`. CI runs `pip-audit --strict` on them, and
  Dependabot proposes updates weekly.

## Supported versions

Only the current `main` branch is maintained.

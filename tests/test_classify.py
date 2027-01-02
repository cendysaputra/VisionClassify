import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from classify import (
    CLASS_NAMES,
    LOW_CONFIDENCE_THRESHOLD,
    MODEL_FILENAME,
    MODEL_INPUT_SIZE,
    TTA_POLICIES,
    TTA_POLICY,
    ImageLoadError,
    average_probabilities,
    class_probabilities,
    horizontal_flip,
    load_image,
    model_path,
    preprocess,
    preview_image,
    softmax,
    summarize_prediction,
    top_indices,
    tta_views,
)


def _png_bytes(image: Image.Image, exif: bytes | None = None) -> bytes:
    buffer = io.BytesIO()
    if exif is None:
        image.save(buffer, format="PNG")
    else:
        image.save(buffer, format="PNG", exif=exif)
    return buffer.getvalue()


def test_class_names_match_cifar10() -> None:
    assert len(CLASS_NAMES) == 10
    assert CLASS_NAMES[0] == "Airplane"
    assert CLASS_NAMES[-1] == "Truck"
    assert len(set(CLASS_NAMES)) == 10


def test_model_path_uses_committed_filename() -> None:
    assert model_path().name == MODEL_FILENAME
    assert model_path(Path("/tmp")).as_posix() == f"/tmp/{MODEL_FILENAME}"


def test_load_image_applies_exif_orientation() -> None:
    image = Image.new("RGB", (3, 1))
    image.putpixel((0, 0), (255, 0, 0))
    image.putpixel((1, 0), (0, 255, 0))
    image.putpixel((2, 0), (0, 0, 255))
    exif = image.getexif()
    # Rotate 90 clockwise
    exif[0x0112] = 6
    loaded = load_image(_png_bytes(image, exif.tobytes()))
    assert loaded.size == (1, 3)
    assert loaded.getpixel((0, 0)) == (255, 0, 0)
    assert loaded.getpixel((0, 2)) == (0, 0, 255)


def test_load_image_rewinds_file_pointer() -> None:
    image = Image.new("RGB", (4, 6), (12, 34, 56))
    buffer = io.BytesIO(_png_bytes(image))
    buffer.seek(3)
    loaded = load_image(buffer)
    assert loaded.size == (4, 6)
    assert loaded.getpixel((0, 0)) == (12, 34, 56)


def test_load_image_converts_grayscale_and_alpha() -> None:
    gray = load_image(_png_bytes(Image.new("L", (5, 5), 128)))
    assert gray.mode == "RGB"
    assert gray.getpixel((0, 0)) == (128, 128, 128)

    rgba = load_image(_png_bytes(Image.new("RGBA", (5, 5), (10, 20, 30, 128))))
    assert rgba.mode == "RGB"
    assert rgba.getpixel((0, 0)) == (10, 20, 30)


def test_load_image_rejects_unreadable_bytes() -> None:
    with pytest.raises(ImageLoadError):
        load_image(b"ini bukan gambar")
    with pytest.raises(ImageLoadError):
        load_image(b"")


@pytest.mark.parametrize("fmt", ["BMP", "TIFF", "GIF"])
def test_load_image_rejects_formats_the_uploader_does_not_offer(fmt: str) -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16), (200, 40, 40)).save(buffer, format=fmt)
    with pytest.raises(ImageLoadError):
        load_image(buffer.getvalue())


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
def test_load_image_accepts_uploader_formats(fmt: str) -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16), (200, 40, 40)).save(buffer, format=fmt)
    assert load_image(buffer.getvalue()).size == (16, 16)


def test_preview_limits_the_long_side() -> None:
    preview = preview_image(Image.new("RGB", (1000, 400), (1, 2, 3)))
    assert max(preview.size) == 512
    assert preview.size[0] > preview.size[1]


def test_square_image_matches_vit_normalization() -> None:
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 256, size=(40, 40, 3), dtype=np.uint8)
    image = Image.fromarray(pixels, mode="RGB")

    resized = image.resize((MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), Image.Resampling.BILINEAR)
    arr = (np.asarray(resized, dtype=np.float32) / 255.0 - 0.5) / 0.5
    expected = np.expand_dims(np.transpose(arr, (2, 0, 1)), 0)

    np.testing.assert_array_equal(preprocess(image), expected)


def test_wide_image_uses_center_instead_of_stretching_edges() -> None:
    image = Image.new("RGB", (64, 32), (255, 0, 0))
    for x in range(16, 48):
        for y in range(32):
            image.putpixel((x, y), (0, 255, 0))

    batch = preprocess(image)
    assert batch.shape == (1, 3, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE)
    assert batch.dtype == np.float32
    assert float(batch.min()) >= -1.0
    assert float(batch.max()) <= 1.0
    assert np.all(batch[0, 1] > 0.95)
    assert np.all(batch[0, 0] < -0.95)


def test_top_indices_are_descending() -> None:
    probabilities = np.array([0.1, 0.7, 0.2, 0, 0, 0, 0, 0, 0, 0])
    assert top_indices(probabilities, 3) == [1, 2, 0]


def test_summarize_prediction_reports_low_confidence() -> None:
    output = np.full((1, 10), 0.1)
    summary = summarize_prediction(output)
    assert summary.label in CLASS_NAMES
    assert summary.confidence == pytest.approx(0.1)
    assert summary.low_confidence
    assert {item.label for item in summary.ranking} == set(CLASS_NAMES)


def test_summarize_prediction_accepts_a_confident_vector() -> None:
    output = np.zeros(10)
    output[3] = 1
    summary = summarize_prediction(output)
    assert summary.label == "Cat"
    assert summary.confidence == pytest.approx(1)
    assert not summary.low_confidence
    assert summary.confidence >= LOW_CONFIDENCE_THRESHOLD


def test_preprocess_accepts_grayscale_directly() -> None:
    batch = preprocess(Image.new("L", (8, 8), 255))
    assert batch.shape == (1, 3, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE)
    assert np.allclose(batch, 1.0)


def test_load_image_reads_webp() -> None:
    image = Image.new("RGB", (8, 8), (9, 8, 7))
    buffer = io.BytesIO()
    image.save(buffer, format="WEBP", lossless=True)
    loaded = load_image(buffer.getvalue())
    assert loaded.getpixel((0, 0)) == (9, 8, 7)


def test_horizontal_flip_mirrors_the_width_axis() -> None:
    batch = np.zeros((1, 3, 2, 3), dtype=np.float32)
    batch[0, 0, 0, 0] = 1
    flipped = horizontal_flip(batch)
    assert flipped.shape == batch.shape
    assert flipped[0, 0, 0, -1] == pytest.approx(1)
    assert flipped[0, 0, 0, 0] == pytest.approx(0)
    assert np.shares_memory(flipped, batch) is False


def test_softmax_normalizes_logits() -> None:
    probs = softmax(np.array([[2.0, 2.0, 2.0]]))
    assert probs.shape == (1, 3)
    assert np.allclose(probs, 1.0 / 3.0)
    with pytest.raises(ValueError, match="nilai yang tidak valid"):
        softmax(np.array([[np.nan, 0.0]]))


def test_average_probabilities_means_the_two_views() -> None:
    views = np.array(
        [
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    )
    averaged = average_probabilities(views)
    assert averaged.shape == (10,)
    assert averaged[0] == pytest.approx(0.5)
    assert averaged[1] == pytest.approx(0.5)
    summary = summarize_prediction(averaged)
    assert summary.label in {"Airplane", "Automobile"}
    assert summary.confidence == pytest.approx(0.5)


def test_average_probabilities_rejects_a_single_vector_shape() -> None:
    with pytest.raises(ValueError, match="Rata-rata membutuhkan bentuk"):
        average_probabilities(np.zeros(10))


def test_class_probabilities_reject_bad_shapes_and_values() -> None:
    with pytest.raises(ValueError, match="Model mengembalikan bentuk"):
        class_probabilities(np.zeros(9))
    with pytest.raises(ValueError, match="Model mengembalikan bentuk"):
        class_probabilities(np.zeros((2, 10)))
    with pytest.raises(ValueError, match="nilai yang tidak valid"):
        class_probabilities(np.full(10, np.nan))


def test_tta_views_are_ordered_per_view() -> None:
    batch = np.random.default_rng(0).random((3, 3, 16, 16), dtype=np.float32)
    views = tta_views(batch, "flip")
    assert views.shape == (6, 3, 16, 16)
    assert np.array_equal(views[:3], batch)
    assert np.array_equal(views[3:], horizontal_flip(batch))
    assert np.array_equal(tta_views(batch, "single"), batch)


def test_every_tta_policy_starts_with_the_plain_image() -> None:
    batch = np.random.default_rng(1).random((2, 3, 16, 16), dtype=np.float32)
    assert TTA_POLICY in TTA_POLICIES
    for name, policy in TTA_POLICIES.items():
        views = tta_views(batch, name)
        assert views.shape[0] == len(policy) * 2
        assert np.array_equal(views[:2], batch)
        assert len(set(policy)) == len(policy)
    with pytest.raises(ValueError, match="Kebijakan TTA tidak dikenal"):
        tta_views(batch, "tidak-ada")


def test_load_image_caps_large_uploads() -> None:
    from classify import DECODE_MAX_SIDE

    for fmt in ("JPEG", "PNG"):
        buffer = io.BytesIO()
        Image.new("RGB", (3000, 1500), (200, 100, 50)).save(buffer, format=fmt)
        loaded = load_image(buffer.getvalue())
        assert max(loaded.size) <= DECODE_MAX_SIDE
        # Aspect ratio is kept, so the centre crop sees the same region.
        assert abs(loaded.width / loaded.height - 2.0) < 0.05


def test_decode_cap_covers_later_resizes() -> None:
    import general
    from classify import DECODE_MAX_SIDE, PREVIEW_MAX_SIDE

    assert DECODE_MAX_SIDE >= PREVIEW_MAX_SIDE
    assert DECODE_MAX_SIDE >= general._MAX_SIDE


def test_load_image_scales_16_bit_grey() -> None:
    ramp = np.linspace(0, 65535, 64 * 64).reshape(64, 64).astype(np.uint16)
    loaded = np.asarray(load_image(_png_bytes(Image.fromarray(ramp))))
    assert loaded.min() == 0
    assert loaded.max() == 255
    # Without scaling nearly every pixel clips to white.
    assert 100 < loaded.mean() < 155


@dataclass
class _Node:
    name: str


class _CifarSession:
    def __init__(self, logits: np.ndarray):
        self.logits = logits
        self.batches: list[tuple[int, ...]] = []

    def get_inputs(self) -> list[_Node]:
        return [_Node("pixel_values")]

    def get_outputs(self) -> list[_Node]:
        return [_Node("logits")]

    def run(self, output_names: list[str] | None, input_feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        assert output_names == ["logits"]
        batch = input_feed["pixel_values"]
        self.batches.append(batch.shape)
        return [np.repeat(self.logits[np.newaxis, :], batch.shape[0], axis=0)]


def test_cifar_backend_sends_one_view_per_policy_entry() -> None:
    from classify import CifarBackend

    logits = np.zeros(len(CLASS_NAMES), dtype=np.float32)
    logits[CLASS_NAMES.index("Ship")] = 6.0
    session = _CifarSession(logits)
    backend = CifarBackend(session)
    image = Image.new("RGB", (90, 60), (10, 80, 160))

    single = backend.predict(image, policy="single")
    flip = backend.predict(image, policy="flip")

    assert session.batches == [
        (1, 3, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE),
        (2, 3, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE),
    ]
    assert single.label == flip.label == "Ship"
    assert single.confidence == pytest.approx(flip.confidence)
    assert not single.low_confidence


@pytest.mark.filterwarnings("ignore::PIL.Image.DecompressionBombWarning")
def test_load_image_refuses_images_over_the_pixel_limit_before_decoding(monkeypatch: pytest.MonkeyPatch) -> None:
    import classify

    # 11 x 10 = 110 pixels: above a limit of 100, but below the 2x point where
    # Pillow itself would raise, so only the explicit size check can catch it.
    monkeypatch.setattr(classify, "MAX_IMAGE_PIXELS", 100)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", Image.MAX_IMAGE_PIXELS)
    buffer = io.BytesIO()
    Image.new("RGB", (11, 10), "white").save(buffer, format="PNG")
    with pytest.raises(ImageLoadError):
        load_image(buffer.getvalue())

    small = io.BytesIO()
    Image.new("RGB", (10, 10), "white").save(small, format="PNG")
    assert load_image(small.getvalue()).size == (10, 10)


def test_preprocess_shrinks_large_images_before_the_final_resize() -> None:
    # A 1024 px square (the decode cap) is first reduced to PREVIEW_MAX_SIDE, then
    # to the model size; the result must still be one normalized 224 x 224 batch.
    batch = preprocess(Image.new("RGB", (1024, 1024), (255, 0, 0)))
    assert batch.shape == (1, 3, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE)
    assert np.allclose(batch[0, 0], 1.0)
    assert np.allclose(batch[0, 1], -1.0)


def test_horizontal_flip_rejects_a_batch_without_four_axes() -> None:
    with pytest.raises(ValueError, match="Batch cermin harus berbentuk"):
        horizontal_flip(np.zeros((3, 224, 224), dtype=np.float32))


def test_average_probabilities_rejects_non_finite_values() -> None:
    views = np.full((2, len(CLASS_NAMES)), 0.1)
    views[1, 3] = np.nan
    with pytest.raises(ValueError, match="Probabilitas berisi nilai yang tidak valid"):
        average_probabilities(views)


def test_top_indices_handles_empty_input_and_non_positive_k() -> None:
    assert top_indices(np.array([]), 3) == []
    assert top_indices(np.array([0.2, 0.8]), 0) == []
    assert top_indices(np.array([0.2, 0.8]), 5) == [1, 0]



def test_tta_views_refuse_an_unknown_policy() -> None:
    batch = np.zeros((1, 3, 4, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="'putar'"):
        tta_views(batch, "putar")



def test_softmax_is_stable_and_works_per_row() -> None:
    logits = np.array([[1000.0, 999.0, 0.0], [0.0, 0.0, 0.0]])
    probs = softmax(logits)
    assert np.isfinite(probs).all()
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert probs[0, 0] > probs[0, 1] > probs[0, 2]
    assert np.allclose(probs[1], 1.0 / 3.0)
    with pytest.raises(ValueError, match="nilai yang tidak valid"):
        softmax(np.array([[np.inf, 0.0]]))



def test_load_cifar_backend_reports_a_missing_file(tmp_path: Path) -> None:
    from classify import load_cifar_backend

    missing = tmp_path / MODEL_FILENAME
    with pytest.raises(FileNotFoundError) as error:
        load_cifar_backend(missing)
    assert error.value.args == (missing,)



def test_cifar_backend_runs_one_prediction_at_a_time() -> None:
    import threading
    import time

    from classify import CifarBackend

    class _SlowSession(_CifarSession):
        def __init__(self) -> None:
            super().__init__(np.zeros(len(CLASS_NAMES), dtype=np.float32))
            self.active = 0
            self.most_active = 0

        def run(self, output_names: list[str] | None, input_feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            self.active += 1
            self.most_active = max(self.most_active, self.active)
            time.sleep(0.02)
            self.active -= 1
            return super().run(output_names, input_feed)

    session = _SlowSession()
    backend = CifarBackend(session)
    batch = np.zeros((1, 3, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), dtype=np.float32)
    threads = [threading.Thread(target=backend.predict_logits, args=(batch,)) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(session.batches) == 4
    assert session.most_active == 1



def test_preview_leaves_the_original_untouched() -> None:
    original = Image.new("RGB", (1000, 500), (40, 50, 60))
    preview = preview_image(original, max_side=100)
    assert preview.size == (100, 50)
    assert original.size == (1000, 500)
    assert preview is not original



def test_center_square_is_centred_and_detached() -> None:
    from classify import center_square

    image = Image.new("RGB", (7, 4), (0, 0, 0))
    image.putpixel((1, 0), (255, 0, 0))
    square = center_square(image)
    assert square.size == (4, 4)
    # Margin (7 - 4) // 2 = 1, so column 1 of the image is column 0 of the square.
    assert square.getpixel((0, 0)) == (255, 0, 0)
    square.putpixel((0, 0), (0, 255, 0))
    assert image.getpixel((1, 0)) == (255, 0, 0)



def test_summarize_prediction_ranks_every_class() -> None:
    output = np.linspace(0.01, 0.1, len(CLASS_NAMES))
    output = output / output.sum()
    summary = summarize_prediction(output)
    probabilities = [item.probability for item in summary.ranking]
    assert [item.label for item in summary.ranking] == list(reversed(CLASS_NAMES))
    assert probabilities == sorted(probabilities, reverse=True)
    assert sum(probabilities) == pytest.approx(1.0)



def test_confidence_at_the_threshold_is_not_low() -> None:
    output = np.zeros(len(CLASS_NAMES))
    output[0] = LOW_CONFIDENCE_THRESHOLD
    output[1] = 1.0 - LOW_CONFIDENCE_THRESHOLD - 0.01
    output[2] = 0.01
    assert not summarize_prediction(output).low_confidence
    output[0] -= 1e-6
    output[2] += 1e-6
    assert summarize_prediction(output).low_confidence



def test_class_probabilities_accept_a_single_batch_row() -> None:
    flat = np.linspace(0.0, 1.0, len(CLASS_NAMES))
    np.testing.assert_array_equal(class_probabilities(flat[np.newaxis, :]), flat)
    np.testing.assert_array_equal(class_probabilities(flat), flat)
    with pytest.raises(ValueError, match="Model mengembalikan bentuk"):
        class_probabilities(np.vstack([flat, flat]))



def test_horizontal_flip_returns_a_contiguous_copy() -> None:
    batch = np.arange(2 * 3 * 2 * 4, dtype=np.float32).reshape(2, 3, 2, 4)
    before = batch.copy()
    flipped = horizontal_flip(batch)
    assert flipped.flags["C_CONTIGUOUS"]
    assert not np.shares_memory(flipped, batch)
    flipped[...] = 0
    np.testing.assert_array_equal(batch, before)



def test_cifar_backend_uses_the_model_tensor_names() -> None:
    from classify import CifarBackend

    class _RenamedSession:
        def __init__(self) -> None:
            self.calls: list[tuple[list[str] | None, list[str]]] = []

        def get_inputs(self) -> list[_Node]:
            return [_Node("input")]

        def get_outputs(self) -> list[_Node]:
            return [_Node("output")]

        def run(self, output_names: list[str] | None, input_feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            self.calls.append((output_names, list(input_feed)))
            return [np.zeros((input_feed["input"].shape[0], len(CLASS_NAMES)), dtype=np.float32)]

    session = _RenamedSession()
    CifarBackend(session).predict(Image.new("RGB", (32, 32)))
    assert session.calls == [(["output"], ["input"])]


def test_load_image_never_copies_a_large_png_at_full_size(monkeypatch: pytest.MonkeyPatch) -> None:
    import classify

    copied: list[tuple[int, int]] = []
    real = classify._to_8bit

    def recording(image: Image.Image) -> Image.Image:
        copied.append(image.size)
        return real(image)

    monkeypatch.setattr(classify, "_to_8bit", recording)
    buffer = io.BytesIO()
    Image.new("RGBA", (4100, 3000), (10, 20, 30, 255)).save(buffer, format="PNG")
    loaded = classify.load_image(buffer.getvalue())
    assert max(copied[0]) < 4100 // 2 + 1
    assert max(loaded.size) <= classify.DECODE_MAX_SIDE
    assert loaded.mode == "RGB"


def test_load_image_keeps_the_exif_rotation_of_a_reduced_png() -> None:
    import classify

    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90° clockwise when shown
    buffer = io.BytesIO()
    Image.new("RGB", (4000, 2000), (200, 10, 10)).save(buffer, format="PNG", exif=exif)
    loaded = classify.load_image(buffer.getvalue())
    assert loaded.height > loaded.width


def test_load_image_falls_back_to_thumbnail_when_reduce_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    import classify

    def failing_reduce(self: Image.Image, factor: int) -> Image.Image:
        raise ValueError("reduce not supported")

    # reduce() is only a memory saving; if Pillow refuses it, the full decode is
    # still shrunk by thumbnail() and the upload is classified as usual.
    monkeypatch.setattr(Image.Image, "reduce", failing_reduce)
    loaded = load_image(_png_bytes(Image.new("RGB", (3000, 1500), (10, 200, 10))))
    assert max(loaded.size) == classify.DECODE_MAX_SIDE
    assert loaded.size == (1024, 512)
    assert loaded.getpixel((0, 0)) == (10, 200, 10)


def test_load_image_turns_palette_and_one_bit_pngs_into_rgb() -> None:
    palette = Image.new("P", (20, 10))
    palette.putpalette([255, 0, 0] + [0, 0, 255] * 255)
    loaded = load_image(_png_bytes(palette))
    assert loaded.mode == "RGB"
    assert loaded.getpixel((0, 0)) == (255, 0, 0)
    one_bit = load_image(_png_bytes(Image.new("1", (20, 10), 1)))
    assert one_bit.mode == "RGB"
    assert one_bit.getpixel((0, 0)) == (255, 255, 255)


def test_load_image_converts_a_cmyk_jpeg_to_rgb() -> None:
    # Print workflows export CMYK JPEGs; convert("RGB") must map the inks, not the raw bytes.
    buffer = io.BytesIO()
    Image.new("CMYK", (20, 10), (0, 255, 255, 0)).save(buffer, format="JPEG", quality=100)
    loaded = load_image(buffer.getvalue())
    assert loaded.mode == "RGB"
    pixel = loaded.getpixel((0, 0))
    assert isinstance(pixel, tuple)
    red, green, blue = pixel[:3]
    assert red > 240
    assert green < 15
    assert blue < 15


def test_load_image_refuses_a_truncated_jpeg_and_an_empty_file() -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (200, 100), (10, 20, 30)).save(buffer, format="JPEG")
    payload = buffer.getvalue()
    with pytest.raises(ImageLoadError, match="tidak dapat dibaca"):
        load_image(payload[: len(payload) // 2])
    with pytest.raises(ImageLoadError, match="tidak dapat dibaca"):
        load_image(b"")


def test_load_image_uses_the_first_frame_of_an_animated_webp() -> None:
    frames = [Image.new("RGB", (20, 10), (255, 0, 0)), Image.new("RGB", (20, 10), (0, 255, 0))]
    buffer = io.BytesIO()
    frames[0].save(buffer, format="WEBP", save_all=True, append_images=frames[1:], lossless=True)
    assert load_image(buffer.getvalue()).getpixel((0, 0)) == (255, 0, 0)

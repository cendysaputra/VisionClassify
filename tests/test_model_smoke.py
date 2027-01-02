import pytest
from PIL import Image

from classify import CLASS_NAMES, load_cifar_backend, model_path


def test_saved_model_outputs_a_probability_distribution() -> None:
    pytest.importorskip("onnxruntime")

    path = model_path()
    if not path.is_file():
        pytest.skip(f"{path.name} missing")

    backend = load_cifar_backend(path)
    image = Image.new("RGB", (48, 36), (30, 120, 200))
    summary = backend.predict(image)

    assert summary.label in CLASS_NAMES
    total = sum(item.probability for item in summary.ranking)
    assert total == pytest.approx(1.0, abs=1e-4)
    assert all(item.probability >= -1e-5 for item in summary.ranking)
    assert len(summary.ranking) == len(CLASS_NAMES)


def test_saved_model_takes_the_preprocessed_input_and_returns_ten_logits() -> None:
    ort = pytest.importorskip("onnxruntime")
    from classify import MODEL_INPUT_SIZE

    path = model_path()
    if not path.is_file():
        pytest.skip(f"{path.name} missing")

    # classify.preprocess builds (1, 3, 224, 224) float input; a model exported for
    # another size or layout would fail only at the first upload.
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    (model_input,) = session.get_inputs()
    (model_output,) = session.get_outputs()
    assert model_input.type == "tensor(float)"
    assert model_input.shape[1:] == [3, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE]
    assert model_output.shape[-1] == len(CLASS_NAMES)

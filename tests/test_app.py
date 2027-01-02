import io
from pathlib import Path
from typing import Never

import pytest
import streamlit as st
from PIL import Image
from streamlit.testing.v1 import AppTest

from classify import CLASS_NAMES, Prediction

# Absolute path: newer Streamlit resolves a relative path against this test file.
APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _png_bytes() -> bytes:
    image = Image.new("RGB", (64, 32), (30, 90, 180))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _app() -> AppTest:
    app = AppTest.from_file(APP_PATH, default_timeout=60)
    app.run()
    return app


def test_home_explains_the_input_and_lists_classes() -> None:
    app = _app()
    assert not app.exception
    assert app.title[0].value == "Klasifikasi Gambar"
    control = app.segmented_control[0]
    assert control.options == ["CIFAR-10", "Umum"]
    assert control.value == "CIFAR-10"
    assert control.proto.label == "Mode klasifikasi"
    assert "224×224" in app.caption[0].value
    allowed = {item.lstrip(".") for item in app.file_uploader[0].allowed_type}
    assert {"jpg", "jpeg", "png", "webp"} <= allowed
    assert app.file_uploader[0].help == "File JPG, PNG, atau WEBP, maksimal 5 MB."
    footer = " ".join(block.value for block in app.markdown)
    for name in CLASS_NAMES:
        assert name in footer


def test_valid_upload_shows_a_prediction() -> None:
    app = _app()
    app.file_uploader[0].upload("objek.png", _png_bytes(), "image/png")
    app.run()

    assert not app.exception
    assert not app.error
    html = " ".join(block.value for block in app.markdown)
    assert 'role="status"' in html
    assert "Hasil prediksi" in html
    assert any(name in html for name in CLASS_NAMES)
    assert app.expander[0].label == "Semua kelas"
    bar_html = " ".join(
        block.value for block in app.markdown if 'role="progressbar"' in block.value
    )
    assert bar_html.count("bar-track") >= 3
    assert "\n\n" not in bar_html
    for line in bar_html.splitlines():
        if line.strip().startswith("<"):
            assert not line.startswith(" ")


def test_invalid_upload_is_rejected_without_a_traceback() -> None:
    app = _app()
    app.file_uploader[0].upload("rusak.png", b"bukan gambar", "image/png")
    app.run()

    assert not app.exception
    assert app.error
    assert "tidak dapat dibaca" in app.error[0].value


def _umum_app(monkeypatch: pytest.MonkeyPatch, mock_kind: str) -> AppTest:
    monkeypatch.setenv("GENERAL_MODEL_MOCK", mock_kind)
    st.cache_resource.clear()
    app = AppTest.from_file(APP_PATH, default_timeout=60)
    app.session_state["classifier_mode"] = "Umum"
    app.run()
    if not app.exception and app.segmented_control and app.segmented_control[0].value != "Umum":
        app.segmented_control[0].set_value("Umum")
        app.run()
    return app


def test_umum_mode_shows_top_five(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _umum_app(monkeypatch, "sure")
    try:
        assert not app.exception
        assert app.segmented_control[0].value == "Umum"
        captions = " ".join(block.value.lower() for block in app.caption)
        assert "bukan model cifar-10" in captions
        app.file_uploader[0].upload("rumah.png", _png_bytes(), "image/png")
        app.run()

        assert not app.exception
        assert not app.error
        html = " ".join(block.value for block in app.markdown)
        status = " ".join(block.value for block in app.markdown if 'role="status"' in block.value)
        assert 'role="status"' in html
        assert "Rumah" in status
        assert "house" in status
        assert "hasil-ragu" not in status
        assert "5 tebakan teratas" in html
        bar_html = " ".join(
            block.value for block in app.markdown if 'role="progressbar"' in block.value
        )
        assert bar_html.count("bar-track") >= 5
        assert app.expander[0].label == "Label yang dikenali"
    finally:
        st.cache_resource.clear()


def test_umum_low_confidence_says_not_sure(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _umum_app(monkeypatch, "unsure")
    try:
        app.file_uploader[0].upload("abstrak.png", _png_bytes(), "image/png")
        app.run()

        assert not app.exception
        status = " ".join(block.value for block in app.markdown if 'role="status"' in block.value)
        assert "Tidak yakin" in status
        assert "not sure" in status
        assert "hasil-ragu" in status
        assert "Komputer" in status
        bar_html = " ".join(
            block.value for block in app.markdown if 'role="progressbar"' in block.value
        )
        assert bar_html.count("bar-track") >= 5
    finally:
        st.cache_resource.clear()


def test_umum_invalid_upload_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _umum_app(monkeypatch, "sure")
    try:
        app.file_uploader[0].upload("rusak.png", b"bukan gambar", "image/png")
        app.run()

        assert not app.exception
        assert app.error
        assert "tidak dapat dibaca" in app.error[0].value
    finally:
        st.cache_resource.clear()


def test_switching_back_to_cifar_shows_the_cifar_page(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _umum_app(monkeypatch, "sure")
    try:
        app.segmented_control[0].set_value("CIFAR-10")
        app.run()

        assert not app.exception
        footer = " ".join(block.value for block in app.markdown)
        assert all(name in footer for name in CLASS_NAMES)
        app.file_uploader[0].upload("objek.png", _png_bytes(), "image/png")
        app.run()
        assert not app.exception
        assert app.expander[0].label == "Semua kelas"
    finally:
        st.cache_resource.clear()


def _count_general_loads(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    import general

    loads: list[int] = []
    real = general.load_backend

    def counting() -> general.GeneralBackend | general._FixedBackend:
        loads.append(1)
        return real()

    monkeypatch.setattr(general, "load_backend", counting)
    return loads


def test_a_model_nobody_uses_any_more_is_released(monkeypatch: pytest.MonkeyPatch) -> None:
    import model_usage

    monkeypatch.setattr(model_usage, "IDLE_SECONDS", 0.0)
    loads = _count_general_loads(monkeypatch)
    app = _umum_app(monkeypatch, "sure")
    try:
        app.segmented_control[0].set_value("CIFAR-10")
        app.run()
        app.segmented_control[0].set_value("Umum")
        app.run()

        assert not app.exception
        assert app.file_uploader
        # Released while nobody used it, so coming back loads it again.
        assert len(loads) == 2
    finally:
        st.cache_resource.clear()


def test_a_model_used_recently_stays_loaded_across_a_mode_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    loads = _count_general_loads(monkeypatch)
    app = _umum_app(monkeypatch, "sure")
    try:
        app.segmented_control[0].set_value("CIFAR-10")
        app.run()
        app.segmented_control[0].set_value("Umum")
        app.run()

        assert not app.exception
        assert app.file_uploader
        # Other visitors may still use it, so a quick switch back reuses the loaded model.
        assert len(loads) == 1
    finally:
        st.cache_resource.clear()


def test_missing_model_file_shows_an_error_instead_of_an_uploader(monkeypatch: pytest.MonkeyPatch) -> None:
    import classify

    monkeypatch.setattr(classify, "MODEL_FILENAME", "tidak-ada.onnx")
    st.cache_resource.clear()
    try:
        app = _app()
        assert not app.exception
        assert app.error
        assert "tidak-ada.onnx" in app.error[0].value
        assert not app.file_uploader
    finally:
        st.cache_resource.clear()


def test_switching_to_umum_shows_the_general_uploader(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GENERAL_MODEL_MOCK", "sure")
    st.cache_resource.clear()
    try:
        app = _app()
        app.segmented_control[0].set_value("Umum")
        app.run()

        assert not app.exception
        assert app.file_uploader
    finally:
        st.cache_resource.clear()


def test_umum_model_failure_shows_its_message_instead_of_an_uploader(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _umum_app(monkeypatch, "kadang")
    try:
        assert not app.exception
        assert app.error
        assert "tidak dikenal" in app.error[0].value
        assert not app.file_uploader
    finally:
        st.cache_resource.clear()


def _upload_with_failing_prediction(monkeypatch: pytest.MonkeyPatch, error: Exception) -> AppTest:
    import classify

    def fail(self: classify.CifarBackend, image: Image.Image, policy: str = classify.TTA_POLICY) -> Never:
        raise error

    monkeypatch.setattr(classify.CifarBackend, "predict", fail)
    st.cache_data.clear()
    app = _app()
    # Unique bytes so a cached result from another test cannot hide the failure.
    payload = _png_bytes() + type(error).__name__.encode()
    app.file_uploader[0].upload("objek.png", payload, "image/png")
    app.run()
    return app


def test_unexpected_prediction_error_shows_a_generic_message(monkeypatch: pytest.MonkeyPatch) -> None:
    try:
        app = _upload_with_failing_prediction(monkeypatch, RuntimeError("onnx meledak"))
        assert not app.exception
        assert "Prediksi gagal" in app.error[0].value
        assert "onnx meledak" not in app.error[0].value
    finally:
        st.cache_data.clear()


def test_general_model_error_message_is_shown_as_written(monkeypatch: pytest.MonkeyPatch) -> None:
    import general

    try:
        app = _upload_with_failing_prediction(
            monkeypatch, general.GeneralModelError("Prediksi mode Umum gagal untuk gambar ini.")
        )
        assert not app.exception
        assert app.error[0].value == "Prediksi mode Umum gagal untuk gambar ini."
    finally:
        st.cache_data.clear()


def test_cifar_model_that_fails_to_load_shows_a_retry_message(monkeypatch: pytest.MonkeyPatch) -> None:
    import classify

    def broken(path: Path | None = None) -> Never:
        raise RuntimeError("berkas ONNX rusak")

    # app.py imports load_cifar_backend by name on every script run, so the
    # patched module attribute is what it picks up.
    monkeypatch.setattr(classify, "load_cifar_backend", broken)
    st.cache_resource.clear()
    try:
        app = _app()
        assert not app.exception
        assert "Muat ulang halaman" in app.error[0].value
        assert "rusak" not in app.error[0].value
        assert not app.file_uploader
    finally:
        st.cache_resource.clear()


def test_upload_result_caches_are_bounded() -> None:
    import ast

    tree = ast.parse(Path(APP_PATH).read_text(encoding="utf-8"))
    bounded = {}
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        for decorator in node.decorator_list:
            if isinstance(decorator, ast.Call) and ast.unparse(decorator.func) == "st.cache_data":
                bounded[node.name] = any(keyword.arg == "max_entries" for keyword in decorator.keywords)
    # Every cached result holds an image preview; an unbounded cache grows with every upload.
    assert bounded == {"classify_upload": True, "classify_upload_general": True}


def test_a_rerun_with_the_same_upload_reuses_the_cached_result(monkeypatch: pytest.MonkeyPatch) -> None:
    import classify

    calls: list[tuple[int, int]] = []
    original = classify.CifarBackend.predict

    def counting(self: classify.CifarBackend, image: Image.Image, policy: str = classify.TTA_POLICY) -> Prediction:
        calls.append(image.size)
        return original(self, image, policy)

    monkeypatch.setattr(classify.CifarBackend, "predict", counting)
    st.cache_data.clear()
    try:
        app = _app()
        app.file_uploader[0].upload("objek.png", _png_bytes() + b"cache", "image/png")
        app.run()
        app.run()
        assert not app.exception
        assert "Hasil prediksi" in " ".join(block.value for block in app.markdown)
        assert len(calls) == 1
    finally:
        st.cache_data.clear()


def test_unexpected_umum_load_error_shows_a_retry_message(monkeypatch: pytest.MonkeyPatch) -> None:
    import general

    def broken() -> Never:
        raise RuntimeError("sesi ONNX meledak")

    monkeypatch.delenv("GENERAL_MODEL_MOCK", raising=False)
    monkeypatch.setattr(general, "load_backend", broken)
    st.cache_resource.clear()
    try:
        app = AppTest.from_file(APP_PATH, default_timeout=60)
        app.session_state["classifier_mode"] = "Umum"
        app.run()
        assert not app.exception
        assert "Muat ulang halaman" in app.error[0].value
        assert "meledak" not in app.error[0].value
        assert not app.file_uploader
    finally:
        st.cache_resource.clear()


def test_umum_mode_with_cached_weights_shows_the_uploader(monkeypatch: pytest.MonkeyPatch) -> None:
    import general

    monkeypatch.setattr(general, "vision_weights_cached", lambda: True)
    app = _umum_app(monkeypatch, "sure")
    try:
        assert not app.exception
        assert not app.error
        assert app.file_uploader
    finally:
        st.cache_resource.clear()


def test_page_still_works_without_the_stylesheet(monkeypatch: pytest.MonkeyPatch) -> None:
    # style.css is optional decoration: a deploy that leaves it out must still
    # show the app, just without the custom styling.
    real_is_file = Path.is_file

    def is_file(path: Path) -> bool:
        return path.name != "style.css" and real_is_file(path)

    monkeypatch.setattr(Path, "is_file", is_file)
    app = _app()
    assert not app.exception
    assert app.title[0].value == "Klasifikasi Gambar"
    assert not any(block.value.startswith("<style>") for block in app.markdown)


def test_page_loads_the_stylesheet_when_it_is_there() -> None:
    app = _app()
    assert any(block.value.startswith("<style>") for block in app.markdown)


def test_cifar_low_confidence_result_explains_why(monkeypatch: pytest.MonkeyPatch) -> None:
    import classify

    ranking = tuple(
        classify.RankedClass(name, probability)
        for name, probability in zip(CLASS_NAMES, [0.31, 0.29] + [0.05] * 8, strict=True)
    )

    def unsure(self: classify.CifarBackend, image: Image.Image, policy: str = classify.TTA_POLICY) -> Prediction:
        return Prediction(ranking[0].label, 0.31, low_confidence=True, ranking=ranking)

    monkeypatch.setattr(classify.CifarBackend, "predict", unsure)
    st.cache_data.clear()
    try:
        app = _app()
        app.file_uploader[0].upload("ragu.png", _png_bytes() + b"ragu", "image/png")
        app.run()
        assert not app.exception
        status = " ".join(block.value for block in app.markdown if 'role="status"' in block.value)
        assert "Keyakinan model di bawah 50%" in status
        assert "Airplane" in status
    finally:
        st.cache_data.clear()


def test_umum_label_list_names_every_label(monkeypatch: pytest.MonkeyPatch) -> None:
    import general_labels

    app = _umum_app(monkeypatch, "sure")
    try:
        assert not app.exception
        listed = " ".join(str(block.value) for block in app.expander[0].markdown)
        for title, _labels in general_labels.labels_by_category():
            assert f"**{title}**" in listed
        missing = [label.name_id for label in general_labels.LABELS if label.name_id not in listed]
        assert missing == []
    finally:
        st.cache_resource.clear()

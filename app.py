"""Streamlit image classifier."""

from __future__ import annotations

import time
from html import escape
from pathlib import Path
from typing import TYPE_CHECKING

import streamlit as st

from classify import (
    CLASS_NAMES,
    CifarBackend,
    ImageLoadError,
    Prediction,
    load_cifar_backend,
    load_image,
    model_path,
    preview_image,
)
from model_usage import ModelUsage
from ui import cifar_unsure_html, general_unsure_html, ranking_html, result_card_html

if TYPE_CHECKING:
    from PIL import Image
    from streamlit.runtime.uploaded_file_manager import UploadedFile

    import general

    # load_backend() returns the fixed test backend when GENERAL_MODEL_MOCK is set.
    GeneralLike = general.GeneralBackend | general._FixedBackend

MODE_CIFAR = "CIFAR-10"
MODE_UMUM = "Umum"
# Extensions offered by the uploader; classify.ALLOWED_FORMATS decodes exactly these.
UPLOAD_TYPES = ("jpg", "jpeg", "png", "webp")

st.set_page_config(
    page_title="Klasifikasi Gambar",
    page_icon="🖼️",
    layout="wide",
)


def load_css(path: Path) -> None:
    """Inject style.css; the page works without it, only less styled."""
    if not path.is_file():
        return
    css = path.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


# Results are cached per uploaded file, so a rerun with the same upload does
# not predict again. Bounded, so a long-running server does not keep a preview
# of every image anyone ever uploaded in memory.
RESULT_CACHE_ENTRIES = 64


@st.cache_data(show_spinner=False, max_entries=RESULT_CACHE_ENTRIES)
def classify_upload(_model: CifarBackend, payload: bytes) -> tuple[Image.Image, Prediction]:
    """Preview and CIFAR-10 prediction for one upload, cached by its bytes.

    The leading underscore tells Streamlit not to hash the model; there is one CIFAR-10
    model, so the bytes alone identify the result.
    """
    image = load_image(payload)
    return preview_image(image), _model.predict(image)


@st.cache_data(show_spinner=False, max_entries=RESULT_CACHE_ENTRIES)
def classify_upload_general(
    payload: bytes, backend_id: str, _backend: GeneralLike
) -> tuple[Image.Image, Prediction]:
    """Preview and General mode prediction for one upload.

    The backend itself is not hashed (leading underscore), so its `cache_id` is part of
    the key instead: results from another model or label pack are never served.
    """
    del backend_id
    image = load_image(payload)
    return preview_image(image), _backend.predict(image)


@st.cache_resource
def get_model() -> CifarBackend:
    """The CIFAR-10 session, loaded once per server and shared by every visitor."""
    return load_cifar_backend()


@st.cache_resource(show_spinner=False)
def get_general_backend() -> GeneralLike:
    """The General mode backend, shared like get_model().

    general is imported here so CIFAR-10 visitors never load the CLIP code or label list.
    """
    import general

    return general.load_backend()


def selected_mode() -> str:
    """The chosen mode, falling back to CIFAR-10 for anything unexpected.

    A list (what segmented_control returns in multi-select mode) or any value other than
    the two modes is handled defensively, so a change in Streamlit cannot crash the page.
    """
    # Typed as object on purpose: Streamlit's stubs promise a str here, and the checks
    # below exist for when the widget hands back something else.
    raw: object = st.segmented_control(
        "Mode klasifikasi",
        options=[MODE_CIFAR, MODE_UMUM],
        default=MODE_CIFAR,
        key="classifier_mode",
        required=True,
        width="stretch",
        help=(
            "CIFAR-10 memakai model DINOv2 ONNX 10 kelas di aplikasi. "
            "Umum mengenali ratusan benda sehari-hari dan mengunduh model sekali."
        ),
    )
    if isinstance(raw, (list, tuple)):
        raw = raw[0] if raw else None
    if raw not in (MODE_CIFAR, MODE_UMUM):
        return MODE_CIFAR
    return str(raw)


@st.cache_resource
def model_usage() -> ModelUsage:
    """One usage record for the whole server, like the cached models themselves."""
    return ModelUsage()


def release_other_model(active: str) -> None:
    """Release a model only when no visitor has used it for a while.

    The cached models are shared by every visitor. Releasing one because this visitor switched
    mode used to unload it for everyone else, who then waited for it to load again.
    """
    usage = model_usage()
    now = time.monotonic()
    usage.mark(active, now)
    stale = usage.idle(active, now)
    if MODE_CIFAR in stale:
        get_model.clear()
    if MODE_UMUM in stale:
        get_general_backend.clear()
    if stale:
        import gc

        gc.collect()


def render_prediction(
    preview: Image.Image,
    prediction: Prediction,
    *,
    image_note: str,
    heading: str,
    top_n: int,
    headline: str,
    unsure_html: str,
    english: str | None,
    all_scores: bool,
) -> None:
    """Preview on the left, result card and the top `top_n` bars on the right.

    `all_scores` adds an expander with every class, which only makes sense for the 10
    CIFAR-10 classes, not for 256 General labels.
    """
    card = result_card_html(headline, prediction.confidence, english, unsure_html)
    bars = ranking_html(heading, prediction.ranking[:top_n])

    col1, col2 = st.columns([1, 1.3])
    with col1:
        st.image(preview, caption="Gambar yang diunggah", width="stretch")
        st.caption(image_note)
    with col2:
        st.markdown(card, unsafe_allow_html=True)
        st.markdown(bars, unsafe_allow_html=True)
        if all_scores:
            with st.expander("Semua kelas"):
                for item in prediction.ranking:
                    st.write(f"{item.label}: {item.probability:.2%}")


def render_footer(class_line: str) -> None:
    """Footer line; `class_line` is inserted as HTML, so callers escape what they pass."""
    st.divider()
    st.markdown(
        f"""
        <div class="footer-kelas">{class_line}</div>
        """,
        unsafe_allow_html=True,
    )


def upload_widget() -> UploadedFile | None:
    """Uploader shared by both modes, so label, file types and size note stay identical."""
    return st.file_uploader(
        "Unggah gambar",
        type=list(UPLOAD_TYPES),
        # Read the limit from .streamlit/config.toml so the note cannot disagree with it.
        help=f"File JPG, PNG, atau WEBP, maksimal {st.get_option('server.maxUploadSize')} MB.",
        key="unggahan",
    )


def show_upload_error(exc: Exception) -> None:
    """Show an Indonesian error for a failed upload, never a traceback."""
    if isinstance(exc, ImageLoadError):
        st.error(str(exc))
        return
    # Matched by name so CIFAR-10 mode never imports general.py (and its label
    # list) just to handle errors. GeneralModelError messages are written for users.
    message = getattr(exc, "args", ("",))
    if exc.__class__.__name__ == "GeneralModelError" and message and message[0]:
        st.error(str(exc))
        return
    st.error("Prediksi gagal untuk gambar ini. Coba file JPG, PNG, atau WEBP lain.")


load_css(Path(__file__).resolve().parent / "style.css")

st.title("Klasifikasi Gambar")
mode = selected_mode()
release_other_model(mode)

uploaded_file = None
if mode == MODE_CIFAR:
    st.write("Model DINOv2 ONNX memprediksi objek ke dalam 10 kelas CIFAR-10.")
    st.caption(
        "Gambar di-crop persegi dari tengah lalu diubah menjadi 224×224 piksel, "
        "jadi objek sebaiknya berada di tengah bingkai."
    )
    model = None
    try:
        model = get_model()
    except FileNotFoundError:
        st.error(
            "Model tidak dapat dimuat. Pastikan berkas "
            f"`{model_path().name}` ada di folder aplikasi, lalu muat ulang halaman."
        )
    except Exception:
        st.error("Model tidak dapat dimuat. Muat ulang halaman, lalu coba lagi.")
    if model is not None:
        uploaded_file = upload_widget()
    if uploaded_file is not None and model is not None:
        try:
            with st.spinner("Memprediksi kelas objek..."):
                preview, prediction = classify_upload(model, uploaded_file.getvalue())
        except Exception as exc:
            show_upload_error(exc)
        else:
            unsure = cifar_unsure_html() if prediction.low_confidence else ""
            render_prediction(
                preview,
                prediction,
                image_note="Model melihat crop tengah 224×224 piksel.",
                heading="3 kelas teratas",
                top_n=3,
                headline=prediction.label,
                unsure_html=unsure,
                english=None,
                all_scores=True,
            )
    render_footer(
        "Kelas yang dikenali: " + escape(", ".join(CLASS_NAMES))
    )
else:
    import general
    import general_labels

    st.write(
        "Mode Umum menebak foto ke dalam ratusan label sehari-hari: orang, rumah, batu, "
        "hewan, makanan, kendaraan, benda, dan pemandangan."
    )
    st.caption(
        "Ini bukan model CIFAR-10. Probabilitas tersebar ke banyak label, jadi angka "
        "tertinggi bisa di bawah 50% meski tebakannya tepat. Gambar yang buram, abstrak, "
        "atau tidak mirip label mana pun ditandai tidak yakin."
    )
    backend = None
    try:
        if general.vision_weights_cached():
            spinner = "Memuat model umum..."
        else:
            size_mb = round(general.VISION_BYTES / 1_000_000)
            spinner = f"Mengunduh model umum (sekitar {size_mb} MB). Unduhan ini sekali per server."
        with st.spinner(spinner):
            backend = get_general_backend()
    except general.GeneralModelError as exc:
        st.error(str(exc))
    except Exception:
        st.error("Model umum tidak dapat dimuat. Muat ulang halaman, lalu coba lagi.")
    if backend is not None:
        uploaded_file = upload_widget()
    if uploaded_file is not None and backend is not None:
        try:
            with st.spinner("Membandingkan gambar dengan label umum..."):
                preview, prediction = classify_upload_general(
                    uploaded_file.getvalue(),
                    backend.cache_id,
                    backend,
                )
        except Exception as exc:
            show_upload_error(exc)
        else:
            if prediction.low_confidence:
                headline = "Tidak yakin"
                english = None
                unsure = general_unsure_html(prediction.label, prediction.confidence)
            else:
                headline = prediction.label
                english = general.english_name(prediction.label)
                unsure = ""
            render_prediction(
                preview,
                prediction,
                image_note="Model memakai bagian tengah foto berukuran 224×224 piksel.",
                heading="5 tebakan teratas",
                top_n=5,
                headline=headline,
                unsure_html=unsure,
                english=english,
                all_scores=False,
            )
    if backend is not None:
        with st.expander("Label yang dikenali"):
            st.caption(
                "Nama di aplikasi memakai bahasa Indonesia. "
                "Model membandingkan foto dengan kalimat bahasa Inggris untuk tiap label."
            )
            for title, labels in general_labels.labels_by_category():
                names = ", ".join(label.name_id for label in labels)
                st.markdown(f"**{title}**")
                st.write(names)
    render_footer(
        "Mode Umum: "
        f"{len(general_labels.LABELS)} label sehari-hari, termasuk orang, rumah, dan batu. "
        "Bukan daftar tertutup 10 kelas."
    )

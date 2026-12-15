"""HTML snippets for the Streamlit page, kept free of Streamlit so they can be tested."""

from __future__ import annotations

from html import escape


def probability_bar_html(label: str, probability: float) -> str:
    """Render one labelled probability bar, clamped to 0..100%."""
    persen = max(0.0, min(100.0, probability * 100))
    safe = escape(label)
    return (
        '<div class="bar-label">'
        f"<span>{safe}</span><span>{persen:.2f}%</span></div>"
        '<div class="bar-track" role="progressbar" aria-valuemin="0" '
        f'aria-valuemax="100" aria-valuenow="{persen:.1f}" aria-label="{safe}">'
        f'<div class="bar-fill" style="width: {persen:.2f}%;"></div></div>'
    )


def cifar_unsure_html() -> str:
    """Note shown under a CIFAR-10 result below the low-confidence threshold."""
    return (
        '<p class="hasil-ragu">Keyakinan model di bawah 50%. '
        "Prediksi bisa meleset jika objek tidak di tengah atau bukan "
        "salah satu kelas yang dikenali.</p>"
    )


def general_unsure_html(nearest: str, confidence: float) -> str:
    """Note shown instead of a General mode label the model is not sure about."""
    return (
        '<p class="hasil-ragu">Tidak yakin (not sure). '
        "Gambar ini tidak cukup dekat dengan label yang dikenali, "
        "atau hampir seri dengan tebakan lain. "
        f"Tebakan terdekat: {escape(nearest)} "
        f"({confidence:.2%}).</p>"
    )

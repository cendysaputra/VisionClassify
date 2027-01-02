"""HTML snippets for the Streamlit page, kept free of Streamlit so they can be tested."""

from __future__ import annotations

import math
from html import escape
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

    from classify import RankedClass


def probability_bar_html(label: str, probability: float) -> str:
    """Render one labelled probability bar, clamped to 0..100%."""
    # min() keeps its first argument when compared with NaN, so without this a
    # NaN probability would draw a full bar labelled 100.00%.
    persen = 0.0 if math.isnan(probability) else max(0.0, min(100.0, probability * 100))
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


def ranking_html(heading: str, ranking: Iterable[RankedClass]) -> str:
    """Heading plus one probability bar per ranked class, as a labelled group."""
    parts = [
        f'<div class="judul-peringkat" id="judul-peringkat">{escape(heading)}</div>',
        '<div role="group" aria-labelledby="judul-peringkat">',
    ]
    parts.extend(probability_bar_html(item.label, item.probability) for item in ranking)
    parts.append("</div>")
    # One line: Markdown would end the HTML block at a blank or indented line.
    return "".join(parts)


def result_card_html(
    headline: str, confidence: float, english: str | None = None, unsure_html: str = ""
) -> str:
    """Main result card, announced to screen readers as a status update."""
    parts = [
        '<div class="hasil-utama" role="status" aria-live="polite">',
        '<div class="hasil-label">Hasil prediksi</div>',
        f'<div class="hasil-kelas">{escape(headline)}</div>',
    ]
    if english:
        parts.append(f'<div class="hasil-en">{escape(english)}</div>')
    parts.append(f'<div class="hasil-yakin">Probabilitas: {confidence:.2%}</div>')
    if unsure_html:
        parts.append(unsure_html)
    parts.append("</div>")
    return "".join(parts)

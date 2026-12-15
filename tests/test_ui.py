from ui import probability_bar_html


def test_probability_bar_is_clamped_to_the_track():
    assert 'style="width: 100.00%;"' in probability_bar_html("Kucing", 1.7)
    assert 'style="width: 0.00%;"' in probability_bar_html("Kucing", -0.2)
    html = probability_bar_html("Kucing", 0.4231)
    assert "<span>42.31%</span>" in html
    assert 'aria-valuenow="42.3"' in html


def test_probability_bar_escapes_the_label():
    html = probability_bar_html('<b>"Truk"</b>', 0.5)
    assert "<b>" not in html
    assert "&lt;b&gt;&quot;Truk&quot;&lt;/b&gt;" in html
    assert "\n" not in html


def test_cifar_unsure_note_names_the_threshold():
    from classify import LOW_CONFIDENCE_THRESHOLD
    from ui import cifar_unsure_html

    html = cifar_unsure_html()
    assert html.startswith('<p class="hasil-ragu">')
    assert f"{LOW_CONFIDENCE_THRESHOLD:.0%}" in html


def test_general_unsure_note_shows_the_escaped_nearest_guess():
    from ui import general_unsure_html

    html = general_unsure_html("Kursi & <meja>", 0.0812)
    assert "Tidak yakin (not sure)" in html
    assert "Kursi &amp; &lt;meja&gt; (8.12%)" in html

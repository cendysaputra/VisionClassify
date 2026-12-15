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

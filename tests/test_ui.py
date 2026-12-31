from ui import probability_bar_html


def test_probability_bar_is_clamped_to_the_track() -> None:
    assert 'style="width: 100.00%;"' in probability_bar_html("Kucing", 1.7)
    assert 'style="width: 0.00%;"' in probability_bar_html("Kucing", -0.2)
    html = probability_bar_html("Kucing", 0.4231)
    assert "<span>42.31%</span>" in html
    assert 'aria-valuenow="42.3"' in html


def test_probability_bar_escapes_the_label() -> None:
    html = probability_bar_html('<b>"Truk"</b>', 0.5)
    assert "<b>" not in html
    assert "&lt;b&gt;&quot;Truk&quot;&lt;/b&gt;" in html
    assert "\n" not in html


def test_cifar_unsure_note_names_the_threshold() -> None:
    from classify import LOW_CONFIDENCE_THRESHOLD
    from ui import cifar_unsure_html

    html = cifar_unsure_html()
    assert html.startswith('<p class="hasil-ragu">')
    assert f"{LOW_CONFIDENCE_THRESHOLD:.0%}" in html


def test_general_unsure_note_shows_the_escaped_nearest_guess() -> None:
    from ui import general_unsure_html

    html = general_unsure_html("Kursi & <meja>", 0.0812)
    assert "Tidak yakin (not sure)" in html
    assert "Kursi &amp; &lt;meja&gt; (8.12%)" in html


def test_ranking_html_is_one_labelled_group() -> None:
    from classify import RankedClass
    from ui import ranking_html

    html = ranking_html("3 kelas teratas", [RankedClass("Kucing", 0.7), RankedClass("Anjing", 0.2)])
    assert html.count('role="progressbar"') == 2
    assert html.index("Kucing") < html.index("Anjing")
    assert 'aria-labelledby="judul-peringkat"' in html
    assert "\n" not in html


def test_result_card_shows_optional_parts_only_when_given() -> None:
    from ui import result_card_html

    plain = result_card_html("Kapal", 0.9123)
    assert 'role="status"' in plain
    assert "Probabilitas: 91.23%" in plain
    assert "hasil-en" not in plain
    assert "hasil-ragu" not in plain

    full = result_card_html("Rumah", 0.53, english="house", unsure_html='<p class="hasil-ragu">x</p>')
    assert '<div class="hasil-en">house</div>' in full
    assert full.endswith('<p class="hasil-ragu">x</p></div>')


def test_probability_bar_draws_nothing_for_a_nan_probability() -> None:
    html = probability_bar_html("Kucing", float("nan"))
    assert 'style="width: 0.00%;"' in html
    assert "<span>0.00%</span>" in html
    assert 'aria-valuenow="0.0"' in html



def test_result_card_escapes_the_label_and_english_name() -> None:
    from ui import result_card_html

    html = result_card_html("<img src=x>", 0.5, english='"rock" & <b>')
    assert "<img" not in html
    assert "<b>" not in html
    assert '<div class="hasil-kelas">&lt;img src=x&gt;</div>' in html
    assert '<div class="hasil-en">&quot;rock&quot; &amp; &lt;b&gt;</div>' in html



def test_ranking_html_escapes_the_heading_and_handles_no_entries() -> None:
    from ui import ranking_html

    html = ranking_html("Top <5>", [])
    assert ">Top &lt;5&gt;</div>" in html
    assert 'role="progressbar"' not in html
    assert html.count("<div") == html.count("</div>")



def test_probability_bar_clamps_infinite_probabilities() -> None:
    assert 'style="width: 100.00%;"' in probability_bar_html("Kucing", float("inf"))
    assert 'style="width: 0.00%;"' in probability_bar_html("Kucing", float("-inf"))



def test_percentages_use_two_decimals_at_both_ends() -> None:
    from ui import general_unsure_html, result_card_html

    assert "Probabilitas: 100.00%" in result_card_html("Kapal", 1.0)
    assert "Probabilitas: 0.00%" in result_card_html("Kapal", 0.0)
    assert "(0.00%)" in general_unsure_html("Kursi", 0.0)
    assert "(12.35%)" in general_unsure_html("Kursi", 0.123456)



def test_every_snippet_stays_on_one_line() -> None:
    from classify import RankedClass
    from ui import cifar_unsure_html, general_unsure_html, ranking_html, result_card_html

    snippets = [
        cifar_unsure_html(),
        general_unsure_html("Kursi", 0.2),
        ranking_html("Peringkat", [RankedClass("Kucing", 0.7)]),
        result_card_html("Rumah", 0.5, english="house", unsure_html=cifar_unsure_html()),
    ]
    assert all("\n" not in snippet for snippet in snippets)

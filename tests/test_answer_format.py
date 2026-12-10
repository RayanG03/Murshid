"""تحويل نص الإجابة إلى HTML (answer_format.py)."""

from answer_format import answer_html


def test_table_and_bold_become_html() -> None:
    text = "المعدل:\n\n| الفئة | 1447 |\n|---|---|\n| طلاب | **96.50** [1] |"
    html = answer_html(text, {1})
    assert "<table>" in html and "<td>طلاب</td>" in html
    assert "<strong>96.50</strong>" in html
    assert "|" not in html and "**" not in html


def test_citation_becomes_button_only_for_sent_sources() -> None:
    html = answer_html("الشرط الأول [1] والثاني [7]", {1, 2})
    assert 'class="cite" data-ref="1"' in html
    assert "[7]" in html and 'data-ref="7"' not in html


def test_raw_html_from_the_model_is_shown_as_text() -> None:
    html = answer_html('نص <script>alert(1)</script> <img src="x" onerror="y">', set())
    assert "<script>" not in html and "<img" not in html
    assert "&lt;script&gt;" in html


def test_images_are_not_loaded_and_links_open_in_new_tab() -> None:
    html = answer_html("![شعار](https://example.com/a.png) [الموقع](https://dar.ksu.edu.sa)", set())
    assert "<img" not in html
    assert 'target="_blank"' in html and 'rel="noopener noreferrer"' in html


def test_javascript_links_are_refused() -> None:
    html = answer_html("[اضغط](javascript:alert(1))", set())
    assert "href=" not in html


def test_single_newline_stays_a_line_break_and_lists_render() -> None:
    html = answer_html("السطر الأول\nالسطر الثاني\n\n- نقطة أ\n- نقطة ب", set())
    assert "<br" in html
    assert html.count("<li>") == 2

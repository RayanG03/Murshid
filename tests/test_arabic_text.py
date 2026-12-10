"""اختبارات تطبيع النص العربي والأعداد الترتيبية (arabic_text.py).

التشغيل:
    python -m pytest tests/test_arabic_text.py
"""

from arabic_text import normalize, ordinal_numbers


def numbers(text: str) -> list[int]:
    return ordinal_numbers(text.split())


def test_ordinal_numbers_read_compound_ordinals() -> None:
    assert numbers("الحادية والثلاثون") == [31]
    assert numbers("الثامنة والخمسين من اللائحة") == [58]
    assert numbers("التاسعة عشرة") == [19]
    assert numbers("الخامسة عشر") == [15]
    assert numbers("الستون") == [60]
    assert numbers("الأولى، يكون نظام الدراسة") == [1]


def test_ordinal_numbers_split_a_list_of_articles() -> None:
    assert numbers("الخامسة والسادسة") == [5, 6]
    assert numbers("الخامسة والعشرون والسادسة والعشرون من اللائحة") == [25, 26]


def test_ordinal_numbers_stop_at_punctuation_and_other_words() -> None:
    assert numbers("الحادية والثلاثون. ٤. في حال") == [31]
    assert numbers("العلمية والمعرفة") == []
    assert numbers("الدراسية") == []


def test_normalize_unifies_hamza_carriers_and_ta_marbuta() -> None:
    assert normalize("مكافأة") == "مكافاه"
    assert normalize("مكافئه") == "مكافاه"
    assert normalize("مسئول") == normalize("مسؤول")


def test_normalize_removes_diacritics_and_converts_digits() -> None:
    assert normalize("المادةُ ٢٥") == "الماده 25"
    assert normalize("يُفصَل") == "يفصل"

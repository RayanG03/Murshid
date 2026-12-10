"""المقاطع المرتبطة (related.py): سطر التقويم في بقية الفصول، والمادة المحال إليها. بلا شبكة.

التشغيل:
    python -m pytest tests/test_related.py
"""

from types import SimpleNamespace

import pytest

import config
import openrouter
from answer import Answerer
from related import Reference, RelatedPassages, article_references
from test_retrieval_flow import fake_encode, no_chat

SHUUN = "اللائحة التنظيمية للشؤون الدراسية"
SULUK = "قواعد السلوك والانضباط الطلابي"
ZIY = "ضوابط الزي والمظهر العام في جامعة الملك سعود"
HARAKAT = "جدول الحركات الأكاديمية 2026-2027"
TABLE = "الجدول الزمني لتقديم الطالب للحركات الأكاديمية للفصل الدراسي {}"


def chunk(
    chunk_id: str,
    body: str,
    doc: str = SHUUN,
    label: str | None = None,
    doc_type: str = "لائحة",
    university: str = "KSU",
) -> dict:
    return {
        "chunk_id": chunk_id,
        "content_hash": chunk_id,
        "university": university,
        "university_ar": config.UNIVERSITY_NAMES[university],
        "doc_title": doc,
        "doc_type": doc_type,
        "article_label": label,
        "body": body,
        "text": body,
        "part": "1/1",
        "is_stub": False,
    }


def row(chunk_id: str, semester: str, action: str, university: str = "KSU") -> dict:
    body = f"الحركة الأكاديمية: {action}؛ البداية: الأحد ٢٠٢٦/٠٩/١٣م؛ النهاية: السبت ٢٠٢٦/١١/٢٨م."
    return chunk(chunk_id, body, HARAKAT, TABLE.format(semester), "تقويم", university)


ROWS = [
    row("ksu_harakat_1_r01", "الأول", "الفرصة الإضافية / إعادة القيد"),
    row("ksu_harakat_1_r05", "الأول", "تقديم السجل الأكاديمي للفصل السابق لطلاب الجامعة الزائر"),
    row("ksu_harakat_1_r07", "الأول", "الاعفاء عن مقرر دراسي للفصل الدراسي الأول"),
    row("ksu_harakat_1_r10", "الأول", "الاعتذار عن مقرر دراسي / فصل دراسي"),
    row("ksu_harakat_1_r20", "الأول", "إجازة منتصف العام الدراسي"),
    row("ksu_harakat_2_r01", "الثاني", "الفرصة الإضافية / إعادة القيد"),
    row("ksu_harakat_2_r05", "الثاني", "الاعفاء عن مقرر دراسي للفصل الدراسي الثاني"),
    row("ksu_harakat_2_r06", "الثاني", "تقديم السجل الأكاديمي للفصل السابق لطالب الجامعة الزائر"),
    row("ksu_harakat_2_r10", "الثاني", "الاعتذار عن مقرر دراسي / فصل دراسي"),
    row("ksu_harakat_2_r20", "الثاني", "إجازة نهاية العام الدراسي"),
    row("ksu_harakat_3_r04", "الصيفي", "الاعتذار عن مقرر دراسي / فصل دراسي"),
]
ARTICLES = [
    chunk("ksu_shuun_art031", "الطالب الغائب عن الاختبار النهائي تكون درجته صفراً في الاختبار."),
    chunk(
        "ksu_shuun_art032",
        "يتاح للطالب التقدم بطلب اختبار بديل… ويُعامل وفق ما ورد في المادة الحادية والثلاثون. ٤. في حال",
    ),
    chunk("ksu_shuun_exec032", "يتقدم الطالب بطلب اختبار بديل إلى مجلس الكلية."),
    chunk("ksu_shuun_art008", "مع مراعاة ما ورد في المادة الأولى، يكون نظام الدراسة…"),
    chunk(
        "ksu_shuun_art053_p1",
        "وفق المادة التاسعة والثلاثين من هذه اللائحة، والمادة السابعة والثلاثين، والمادة السابعة والخمسين.",
    ),
    chunk("ksu_suluk_art005_p1", "يعد مخالفة ما يأتي: ١. …", SULUK),
    chunk("ksu_suluk_art005_p2", "١٦. مخالفة ضوابط الزي…", SULUK),
    chunk(
        "ksu_ziy_art019",
        "تعد مخالفة الطالب من المخالفات المنصوص عليها في البند (١٦) من المادة الخامسة من قواعد السلوك "
        "والانضباط الطلابي بجامعة الملك سعود، وتُتخذ بشأنها الإجراءات.",
        ZIY,
    ),
] + [chunk(f"ksu_shuun_art001_p{n}", "تعريفات", SHUUN) for n in range(1, 4)]
CHUNKS = ROWS + ARTICLES
BY_ID = {item["chunk_id"]: item for item in CHUNKS}


def hits(*chunk_ids: str) -> list[dict]:
    return [dict(BY_ID[chunk_id], score=0.5) for chunk_id in chunk_ids]


def ids(passages: list[dict]) -> list[str]:
    return [passage["chunk_id"] for passage in passages]


@pytest.fixture
def related() -> RelatedPassages:
    return RelatedPassages(CHUNKS)


def test_references_name_the_article_and_its_document() -> None:
    assert article_references("ويُعامل وفق ما ورد في المادة الحادية والثلاثون. ٤. في حال") == [
        Reference("art", 31, None)
    ]
    assert article_references(BY_ID["ksu_ziy_art019"]["body"]) == [
        Reference("art", 5, "قواعد السلوك والانضباط الطلابي بجامعة الملك سعود")
    ]
    assert article_references("وفق المادتين (٦٥ و٦٦) من اللائحة التنظيمية للشؤون الدراسية.") == [
        Reference("art", 65, "اللائحة التنظيمية للشؤون الدراسية"),
        Reference("art", 66, "اللائحة التنظيمية للشؤون الدراسية"),
    ]
    assert article_references("القاعدة التنفيذية للمادة التاسعة عشرة من هذه اللائحة.") == [
        Reference("exec", 19, "هذه اللائحة")
    ]


def test_words_that_are_not_references_are_ignored() -> None:
    text = "تقدم عمادة القبول والتسجيل المادة العلمية للاختبار، وتطرح مادة السنة الأولى المشتركة."
    assert article_references(text) == []


def test_calendar_row_brings_the_same_action_in_the_other_semesters(related) -> None:
    expanded = related.expand(hits("ksu_shuun_art031", "ksu_harakat_2_r10"))
    assert ids(expanded) == [
        "ksu_shuun_art031",
        "ksu_harakat_1_r10",
        "ksu_harakat_2_r10",
        "ksu_harakat_3_r04",
    ]
    assert [passage.get("related_to") for passage in expanded[1:]] == [
        "ksu_harakat_2_r10",
        None,
        "ksu_harakat_2_r10",
    ]


def test_semester_names_and_one_letter_differences_do_not_split_an_action(related) -> None:
    assert ids(related.semester_rows(BY_ID["ksu_harakat_2_r05"])) == [
        "ksu_harakat_1_r07",
        "ksu_harakat_2_r05",
    ]
    assert ids(related.semester_rows(BY_ID["ksu_harakat_2_r06"])) == [
        "ksu_harakat_1_r05",
        "ksu_harakat_2_r06",
    ]


def test_different_events_stay_apart(related) -> None:
    assert ids(related.semester_rows(BY_ID["ksu_harakat_2_r20"])) == ["ksu_harakat_2_r20"]


def test_referenced_article_follows_the_passage_that_cites_it(related) -> None:
    expanded = related.expand(hits("ksu_shuun_exec032", "ksu_shuun_art032", "ksu_harakat_1_r20"))
    assert ids(expanded) == [
        "ksu_shuun_exec032",
        "ksu_shuun_art032",
        "ksu_shuun_art031",
        "ksu_harakat_1_r20",
    ]
    assert expanded[2]["related_to"] == "ksu_shuun_art032"


def test_reference_to_another_document_brings_every_part_of_the_article(related) -> None:
    expanded = related.expand(hits("ksu_ziy_art019"))
    assert ids(expanded) == ["ksu_ziy_art019", "ksu_suluk_art005_p1", "ksu_suluk_art005_p2"]


def test_long_articles_and_lists_of_references_are_not_added(related) -> None:
    assert ids(related.expand(hits("ksu_shuun_art008"))) == ["ksu_shuun_art008"]
    assert ids(related.expand(hits("ksu_shuun_art053_p1"))) == ["ksu_shuun_art053_p1"]


def test_passages_already_chosen_are_not_repeated(related) -> None:
    chosen = hits("ksu_shuun_art032", "ksu_shuun_art031", "ksu_harakat_3_r04", "ksu_harakat_1_r10")
    expanded = related.expand(chosen)
    assert ids(expanded) == [
        "ksu_shuun_art032",
        "ksu_shuun_art031",
        "ksu_harakat_2_r10",
        "ksu_harakat_3_r04",
        "ksu_harakat_1_r10",
    ]


def test_limits_cap_what_is_added(related, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "RELATED_MAX_ROWS", 1)
    monkeypatch.setattr(config, "RELATED_MAX_ARTICLES", 0)
    expanded = related.expand(hits("ksu_harakat_2_r10", "ksu_shuun_art032"))
    assert ids(expanded) == ["ksu_harakat_1_r10", "ksu_harakat_2_r10", "ksu_shuun_art032"]


def keep_order(model: str, query: str, documents: list[str]) -> dict:
    return {"order": list(range(len(documents))), "cost": 0.0}


@pytest.mark.parametrize("university", ["KSU", "KAU"])
def test_only_ksu_answers_get_related_passages(
    university: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [
        row(f"{university.lower()}_harakat_1_r10", "الأول", "الاعتذار عن مقرر دراسي", university),
        row(f"{university.lower()}_harakat_2_r10", "الثاني", "الاعتذار عن مقرر دراسي", university),
    ]

    def search(query: str, k: int, university: str, query_vector=None) -> list[dict]:
        return [dict(rows[1], score=0.5)]

    monkeypatch.setattr(openrouter, "chat", no_chat)
    monkeypatch.setattr(openrouter, "rerank", keep_order)
    retriever = SimpleNamespace(chunks=rows, search=search, encode=fake_encode)
    result = Answerer(retriever).retrieve("متى آخر يوم للاعتذار عن مقرر؟", university)
    if university == "KSU":
        assert ids(result["hits"]) == ["ksu_harakat_1_r10", "ksu_harakat_2_r10"]
        assert result["related"] == ["ksu_harakat_1_r10"]
    else:
        assert ids(result["hits"]) == ["kau_harakat_2_r10"]
        assert result["related"] == []

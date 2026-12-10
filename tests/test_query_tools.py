"""فلتر المرحلة وتفكيك السؤال متعدد الأجزاء وتعليمات الإجابة (answer.py)، بلا شبكة.

التشغيل:
    python -m pytest tests/test_query_tools.py
"""

import pytest

import config
import openrouter
from answer import (
    Answerer,
    combine_parts,
    decomposition_parts,
    level_filter,
    needs_decomposition,
)
from test_retrieval_flow import fake_hit, fake_retriever, no_chat

PARTS = ["ما شروط تأجيل الدراسة؟", "ما فترة تأجيل الدراسة في جدول الحركات الأكاديمية؟"]
REWRITE = "ما شروط تأجيل الدراسة وفترته؟"
LONG = (
    "السلام عليكم، أنا طالب في السنة الثانية بكلية العلوم وظروفي العائلية صعبة هالفترة "
    "وأبي أرتاح شوي، هل أقدر أأجل الترم الجاي؟ وإذا أقدر متى آخر يوم أقدم فيه على التأجيل؟"
)
TWO_QUESTIONS = "ظروفي صعبة هالفترة. هل أقدر أأجل الترم الجاي؟ ومتى آخر يوم للتأجيل؟"


def staged_hit(chunk_id: str, stage: str = config.UNDERGRADUATE_STAGE) -> dict:
    return dict(fake_hit(chunk_id), stage=stage)


def keep_order(model: str, query: str, documents: list[str]) -> dict:
    return {"order": list(range(len(documents))), "cost": 0.0}


def split_chat(model: str, messages: list[dict], max_tokens: int, temperature: float, **kw) -> dict:
    """نموذج وهمي: طلب التفكيك (يُعرف بحده من الرموز) يرد بالأجزاء، وطلب الصياغة بالصياغة."""
    split = max_tokens == config.DECOMPOSE_MAX_TOKENS
    return {"content": "\n".join(PARTS) if split else REWRITE, "model": model, "cost": 0.001}


def test_graduate_question_drops_the_undergraduate_regulation() -> None:
    keep = level_filter("ما ضوابط تأجيل الدراسة في مرحلة الماجستير؟")
    assert not keep(staged_hit("ksu_shuun_art054"))
    assert keep(staged_hit("ksu_ulya_qawaid_art022", config.GRADUATE_STAGE))
    assert keep(staged_hit("ksu_harakat_sec_1_r04"))


def test_other_questions_drop_graduate_documents() -> None:
    keep = level_filter("ما ضوابط تأجيل الدراسة؟")
    assert keep(staged_hit("ksu_shuun_art054"))
    assert not keep(staged_hit("ksu_ulya_qawaid_art022", config.GRADUATE_STAGE))


def test_question_naming_both_levels_keeps_everything() -> None:
    assert level_filter("هل يسجل طالب البكالوريوس مقررات في الماجستير؟") is None


def test_follow_up_keeps_the_level_of_its_rewrite(monkeypatch: pytest.MonkeyPatch) -> None:
    def search(query: str, k: int, university: str, query_vector=None) -> list[dict]:
        return [
            staged_hit("ksu_shuun_art054"),
            staged_hit("ksu_ulya_qawaid_art022", config.GRADUATE_STAGE),
        ]

    def chat(model: str, messages: list[dict], max_tokens: int, temperature: float, **kw) -> dict:
        return {"content": "ما ضوابط تأجيل الدراسة في مرحلة الماجستير؟", "model": model, "cost": 0.0}

    monkeypatch.setattr(openrouter, "chat", chat)
    monkeypatch.setattr(openrouter, "rerank", keep_order)
    history = [{"question": "كم مدة الماجستير؟", "answer": "سنتان [1]."}]
    result = Answerer(fake_retriever(search), use_rewriter=True).retrieve(
        "طيب واذا ابي أأجل؟", "KSU", history=history
    )
    assert [hit["chunk_id"] for hit in result["hits"]] == ["ksu_ulya_qawaid_art022"]


def test_decomposition_lines_are_cleaned() -> None:
    text = f"1. {PARTS[0]}\n- {PARTS[1]}\n\nOutput:\n{PARTS[0]}"
    assert decomposition_parts(text) == PARTS


def test_parts_take_turns_then_the_main_list_fills(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "DECOMPOSE_PER_PART", 2)
    first = [fake_hit(c) for c in ["a1", "a2", "a3"]]
    second = [fake_hit(c) for c in ["b1", "a1", "b3"]]
    main = [fake_hit(c) for c in ["m1", "b1", "m2", "m3"]]
    combined = combine_parts([first, second], main, 6)
    assert [hit["chunk_id"] for hit in combined] == ["a1", "b1", "a2", "m1", "m2", "m3"]


def test_long_question_is_split_and_each_part_is_ranked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reranked = []

    def rerank(model: str, query: str, documents: list[str]) -> dict:
        reranked.append(query)
        return keep_order(model, query, documents)

    monkeypatch.setattr(openrouter, "chat", split_chat)
    monkeypatch.setattr(openrouter, "rerank", rerank)
    assert len(LONG) > config.DECOMPOSE_MIN_CHARS
    result = Answerer(fake_retriever(), use_rewriter=True).retrieve(LONG, "KSU")
    assert sorted(reranked) == sorted([REWRITE, *PARTS])
    assert result["search_parts"] == PARTS
    assert result["cost"] == pytest.approx(0.002)
    ids = [hit["chunk_id"] for hit in result["hits"]]
    assert len(ids) == config.DECOMPOSE_TOP_K
    assert ids[:2] == [f"{PARTS[0]}-0", f"{PARTS[1]}-0"]


def test_short_message_asking_two_questions_is_split(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(openrouter, "chat", split_chat)
    monkeypatch.setattr(openrouter, "rerank", keep_order)
    assert len(TWO_QUESTIONS) <= config.DECOMPOSE_MIN_CHARS
    result = Answerer(fake_retriever(), use_rewriter=True).retrieve(TWO_QUESTIONS, "KSU")
    assert result["search_parts"] == PARTS


def test_repeated_question_marks_are_one_question() -> None:
    assert not needs_decomposition("ليش المراقب ما دخلني الاختبار؟؟")
    assert not needs_decomposition("ابي أأجل الترم")
    assert needs_decomposition(TWO_QUESTIONS)
    assert needs_decomposition(LONG)


def test_short_question_is_not_split(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def chat(model: str, messages: list[dict], max_tokens: int, temperature: float, **kw) -> dict:
        calls.append(max_tokens)
        return {"content": REWRITE, "model": model, "cost": 0.0}

    monkeypatch.setattr(openrouter, "chat", chat)
    monkeypatch.setattr(openrouter, "rerank", keep_order)
    result = Answerer(fake_retriever(), use_rewriter=True).retrieve("ابي أأجل الترم", "KSU")
    assert calls == [config.QUERY_REWRITE_MAX_TOKENS]
    assert result["search_parts"] == []
    assert len(result["hits"]) == config.TOP_K


def test_other_universities_search_with_the_question_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def search(query: str, k: int, university: str, query_vector=None) -> list[dict]:
        return [staged_hit("kau_ulya_sec_1", config.GRADUATE_STAGE), staged_hit("kau_sec_2")]

    monkeypatch.setattr(openrouter, "chat", no_chat)
    monkeypatch.setattr(openrouter, "rerank", keep_order)
    result = Answerer(fake_retriever(search), use_rewriter=True).retrieve("ابي أأجل الترم", "KAU")
    assert result["search_query"] is None
    assert [hit["chunk_id"] for hit in result["hits"]] == ["kau_ulya_sec_1", "kau_sec_2"]


def test_answer_instructions_name_the_question_university(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    systems = []

    def chat(model: str, messages: list[dict], max_tokens: int, temperature: float, **kw) -> dict:
        systems.append(messages[0]["content"])
        return {"content": "جواب [1]", "model": model, "cost": 0.0}

    monkeypatch.setattr(openrouter, "chat", chat)
    hit = dict(fake_hit("a"), doc_type="لائحة", version=None, part="1/1")
    Answerer(fake_retriever()).generate_answer("سؤال", [hit], [], "KSU")
    assert "{university}" not in systems[0]
    assert "جامعة الملك سعود" in systems[0]


def test_prompts_name_no_other_university() -> None:
    for path in (
        config.SYSTEM_PROMPT_FILE,
        config.QUERY_REWRITE_PROMPT_FILE,
        config.DECOMPOSE_PROMPT_FILE,
    ):
        text = path.read_text(encoding="utf-8")
        for name in ("عبدالعزيز", "عبد العزيز", "Abdulaziz", "KAU", "المؤسس"):
            assert name not in text, f"{path.name} يذكر {name}"

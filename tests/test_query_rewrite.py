"""إعادة صياغة السؤال قبل البحث، بلا شبكة: نموذج الصياغة والمرتِّب مستبدلان بدوال ثابتة.

التشغيل:
    python -m pytest tests/test_query_rewrite.py
"""

import pytest

import config
import openrouter
from answer import Answerer, clean_rewrite, merge_candidates, rewrite_messages
from test_retrieval_flow import fake_hit, fake_retriever

FORMAL = "ما شروط التحويل من مسار الكليات الإنسانية إلى مسار الكليات العلمية؟"


def fixed_chat(content: str, calls: list | None = None):
    def chat(model: str, messages: list[dict], max_tokens: int, temperature: float, **kw) -> dict:
        if calls is not None:
            calls.append({"messages": messages, **kw})
        return {"content": content, "model": model, "cost": 0.001}

    return chat


def keep_order(model: str, query: str, documents: list[str]) -> dict:
    return {"order": list(range(len(documents))), "cost": 0.0}


def test_search_runs_with_the_question_and_its_formal_rewrite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    searched = []
    reranked = []

    def search(query: str, k: int, university: str, query_vector=None) -> list[dict]:
        searched.append(query)
        return [fake_hit(f"{query}-{n}") for n in range(3)]

    def rerank(model: str, query: str, documents: list[str]) -> dict:
        reranked.append(query)
        return keep_order(model, query, documents)

    calls = []
    monkeypatch.setattr(openrouter, "chat", fixed_chat(FORMAL, calls))
    monkeypatch.setattr(openrouter, "rerank", rerank)
    answerer = Answerer(fake_retriever(search), use_rewriter=True)
    result = answerer.retrieve("ابي احول من الإنساني للعلمي", "KSU")

    assert searched == ["ابي احول من الإنساني للعلمي", FORMAL]
    assert reranked == [FORMAL]
    assert result["search_query"] == FORMAL
    assert result["cost"] == pytest.approx(0.001)
    assert calls[0]["reasoning"] is config.QUERY_REWRITE_REASONING
    assert "جامعة الملك سعود" in calls[0]["messages"][1]["content"]
    ids = [hit["chunk_id"] for hit in result["hits"]]
    assert ids == [f"{FORMAL}-0", "ابي احول من الإنساني للعلمي-0", f"{FORMAL}-1",
                   "ابي احول من الإنساني للعلمي-1"]


def test_failed_rewrite_searches_with_the_question_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken_chat(*args: object, **kwargs: object) -> dict:
        raise RuntimeError("OpenRouter لا يرد")

    monkeypatch.setattr(openrouter, "chat", broken_chat)
    monkeypatch.setattr(openrouter, "rerank", keep_order)
    result = Answerer(fake_retriever(), use_rewriter=True).retrieve("سؤال", "KSU")
    assert result["search_query"] is None
    assert [hit["chunk_id"] for hit in result["hits"]] == [f"سؤال-{n}" for n in range(4)]


def test_answer_shaped_rewrite_is_ignored() -> None:
    assert clean_rewrite("«ما شروط التحويل؟»") == "ما شروط التحويل؟"
    assert clean_rewrite("السؤال: ما شروط التحويل؟") == "ما شروط التحويل؟"
    assert clean_rewrite("   ") is None
    assert clean_rewrite("ك" * (config.QUERY_REWRITE_MAX_CHARS + 1)) is None


def test_follow_up_rewrite_sees_the_earlier_questions() -> None:
    history = [{"question": "كم مرة أقدر أأجل الدراسة؟", "answer": "فصلين متتاليين [1]."}]
    messages = rewrite_messages("تعليمات", "وفي الماجستير؟", history, "KAU")
    user = messages[1]["content"]
    assert "جامعة الملك عبدالعزيز" in user
    assert "كم مرة أقدر أأجل الدراسة؟" in user
    assert "فصلين متتاليين" not in user
    assert user.endswith("السؤال: وفي الماجستير؟")


def test_merge_alternates_and_drops_repeats() -> None:
    first = [fake_hit(c) for c in ["a", "b", "c"]]
    second = [fake_hit(c) for c in ["b", "x", "y"]]
    merged = merge_candidates(first, second, 4)
    assert [hit["chunk_id"] for hit in merged] == ["a", "b", "x", "c"]


def test_merge_drops_the_same_text_from_another_document() -> None:
    first = [fake_hit("kau_qabul_sec_1")]
    second = [dict(fake_hit("kau_tahwil_khariji_sec_1"), content_hash="kau_qabul_sec_1")]
    assert [hit["chunk_id"] for hit in merge_candidates(first, second, 4)] == ["kau_qabul_sec_1"]

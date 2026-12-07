"""سجل الأسئلة في SQLite: الجواب يُحفظ، والسؤال الفاشل يُحفظ مع خطئه، والنقل لا يكرر."""

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

import answer
import openrouter
import request_db
from answer import Answerer
from test_api_history import fake_encode, fake_search


def fake_rerank(model: str, query: str, documents: list[str]) -> dict:
    return {"order": list(range(len(documents))), "cost": 0.0}


def rows(path: Path) -> list[sqlite3.Row]:
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    result = connection.execute("SELECT * FROM requests ORDER BY id").fetchall()
    connection.close()
    return result


def answerer(monkeypatch: pytest.MonkeyPatch, db: Path) -> Answerer:
    monkeypatch.setattr(answer, "REQUEST_DB", db)
    monkeypatch.setattr(openrouter, "rerank", fake_rerank)
    return Answerer(SimpleNamespace(chunks=[], search=fake_search, encode=fake_encode))


def test_question_and_answer_are_saved(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    db = tmp_path / "requests.db"

    def fake_chat(model: str, messages: list[dict], max_tokens: int, temperature: float) -> dict:
        return {"content": "الحد الأدنى 2.75 [1]", "model": model, "cost": 0.01}

    monkeypatch.setattr(openrouter, "chat", fake_chat)
    answerer(monkeypatch, db).ask("كم أقل معدل؟", "KSU")

    [row] = rows(db)
    assert row["question"] == "كم أقل معدل؟"
    assert row["answer"] == "الحد الأدنى 2.75 [1]"
    assert row["university"] == "KSU"
    assert row["grounded"] == 1
    assert row["error"] is None
    assert len(json.loads(row["chunk_ids"])) > 0


def test_failed_question_is_saved_with_its_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    db = tmp_path / "requests.db"

    def broken_chat(model: str, messages: list[dict], max_tokens: int, temperature: float) -> dict:
        raise RuntimeError("OpenRouter لا يرد")

    monkeypatch.setattr(openrouter, "chat", broken_chat)
    with pytest.raises(RuntimeError):
        answerer(monkeypatch, db).ask("كم أقل معدل؟", "KSU")

    [row] = rows(db)
    assert row["question"] == "كم أقل معدل؟"
    assert row["answer"] is None
    assert row["error"] == "OpenRouter لا يرد"


def test_import_skips_questions_already_in_the_table(tmp_path: Path) -> None:
    jsonl = tmp_path / "requests.jsonl"
    db = tmp_path / "requests.db"
    record = {"time": "2026-12-06T14:04:57", "university": "KSU", "question": "سؤال", "cost": 0.1}
    jsonl.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")

    assert request_db.import_jsonl(jsonl, db) == 1
    assert request_db.import_jsonl(jsonl, db) == 0
    [row] = rows(db)
    assert row["answer"] is None
    assert row["chunk_ids"] == "[]"

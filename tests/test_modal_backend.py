"""خدمة المتجهات في Modal: طلب واحد للسؤال يكفي للبحثين، وتعطّلها يعطي رسالة واضحة.

لا تتصل بـ Modal: تستبدل modal.Cls.from_name بخدمة وهمية.
"""

from pathlib import Path

import modal
import numpy as np
import pytest

import config
from retrieve import Retriever
from test_index_files import build_index


class FakeEmbed:
    def __init__(self, calls: list[list[str]]) -> None:
        self.calls = calls

    def remote(self, texts: list[str]) -> dict:
        self.calls.append(texts)
        return {"dense": [[1.0, 0.0, 0.0, 0.0] for _ in texts], "sparse": [{"1": 0.5} for _ in texts]}


def modal_retriever(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, service) -> Retriever:
    build_index(tmp_path)
    monkeypatch.setattr(config, "EMBEDDING_BACKEND", "modal")
    monkeypatch.setattr(modal.Cls, "from_name", lambda app, name: service)
    return Retriever(tmp_path, use_qdrant=False)


def test_one_modal_call_gives_vector_and_word_weights(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = []

    def service():
        embedder = type("Embedder", (), {})()
        embedder.embed = FakeEmbed(calls)
        return embedder

    retriever = modal_retriever(monkeypatch, tmp_path, service)
    vector = retriever.encode(["سؤال"])[0]
    weights = retriever.query_sparse_weights("سؤال")

    assert np.array_equal(vector, np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    assert weights == {"1": 0.5}
    assert calls == [["سؤال"]]
    assert retriever.model is None


def test_unreachable_modal_gives_a_clear_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def missing_service():
        raise modal.exception.NotFoundError("App not found")

    retriever = modal_retriever(monkeypatch, tmp_path, missing_service)
    with pytest.raises(RuntimeError, match="modal deploy"):
        retriever.encode(["سؤال"])


def test_unknown_backend_is_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    build_index(tmp_path)
    monkeypatch.setattr(config, "EMBEDDING_BACKEND", "gpu")
    with pytest.raises(ValueError):
        Retriever(tmp_path, use_qdrant=False)

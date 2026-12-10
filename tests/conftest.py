"""إعدادات مشتركة للاختبارات.

إعادة صياغة السؤال (answer.py) تستدعي نموذج محادثة قبل البحث؛ اختبارات البحث والسجل
والمحادثة تختبر غيرها، فتُطفأ لها هنا. tests/test_query_rewrite.py يشغّلها صراحة.
"""

import pytest

import config


@pytest.fixture(autouse=True)
def no_query_rewrite(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "QUERY_REWRITE", False)

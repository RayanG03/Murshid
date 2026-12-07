"""سجل الأسئلة في SQLite: لكل سؤال على /api/answer صف فيه السؤال والجواب والمصادر والكلفة.

الملف logs/requests.db (مجلد logs خارج git). يكتب فيه answer.py بعد كل سؤال، ومعه الأسئلة
التي فشلت (عمود error). السجل القديم logs/requests.jsonl يبقى يُكتب احتياطاً.

افتح الملف ببرنامج DB Browser for SQLite، أو من هنا:
    python request_db.py              آخر 20 سؤالاً
    python request_db.py --last 50
    python request_db.py --import     ينقل أسئلة requests.jsonl القديمة (لا يكرر الموجود)
"""

import argparse
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    time          TEXT NOT NULL,
    university    TEXT,
    question      TEXT NOT NULL,
    answer        TEXT,
    history_turns INTEGER,
    search_query  TEXT,
    reranked      INTEGER,
    rerank_failed INTEGER,
    chunk_ids     TEXT,
    model_used    TEXT,
    seconds       REAL,
    refused       INTEGER,
    grounded      INTEGER,
    cost          REAL,
    error         TEXT
)
"""
COLUMNS = (
    "time",
    "university",
    "question",
    "answer",
    "history_turns",
    "search_query",
    "reranked",
    "rerank_failed",
    "chunk_ids",
    "model_used",
    "seconds",
    "refused",
    "grounded",
    "cost",
    "error",
)
INSERT = f"INSERT INTO requests ({', '.join(COLUMNS)}) VALUES ({', '.join('?' * len(COLUMNS))})"


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.execute(SCHEMA)
    return connection


def row_values(record: dict) -> tuple:
    """قيم الصف بترتيب COLUMNS؛ قائمة المقاطع تُحفظ نص JSON."""
    values = dict(record)
    values["chunk_ids"] = json.dumps(values.get("chunk_ids") or [], ensure_ascii=False)
    return tuple(values.get(column) for column in COLUMNS)


def save(record: dict, path: Path = config.REQUEST_DB_FILE) -> None:
    with closing(connect(path)) as connection, connection:
        connection.execute(INSERT, row_values(record))


def import_jsonl(
    jsonl: Path = config.REQUEST_LOG_FILE, path: Path = config.REQUEST_DB_FILE
) -> int:
    """ينقل أسطر requests.jsonl إلى الجدول، ويتخطى ما سبق نقله (الوقت والسؤال نفسهما)."""
    if not jsonl.exists():
        return 0
    added = 0
    with closing(connect(path)) as connection, connection:
        for line in jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            exists = connection.execute(
                "SELECT 1 FROM requests WHERE time = ? AND question = ?",
                (record["time"], record["question"]),
            ).fetchone()
            if not exists:
                connection.execute(INSERT, row_values(record))
                added += 1
    return added


def last(count: int, path: Path = config.REQUEST_DB_FILE) -> list[sqlite3.Row]:
    with closing(connect(path)) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            "SELECT * FROM requests ORDER BY id DESC LIMIT ?", (count,)
        ).fetchall()
    return list(reversed(rows))


def main() -> None:
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--last", type=int, default=20, help="كم سؤالاً يُعرض")
    parser.add_argument("--import", dest="do_import", action="store_true")
    args = parser.parse_args()

    if args.do_import:
        print(f"نُقل {import_jsonl()} سؤالاً إلى {config.REQUEST_DB_FILE}")
        return
    for row in last(args.last):
        print(f"#{row['id']}  {row['time']}  {row['university']}")
        print(f"س: {row['question']}")
        reply = f"خطأ: {row['error']}" if row["error"] else row["answer"] or "—"
        print(f"ج: {reply}")
        print("─" * 70)


if __name__ == "__main__":
    main()

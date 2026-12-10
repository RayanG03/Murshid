"""تقييم سيناريو50: 50 سؤال سيناريو لجامعة الملك سعود (data/eval/scenario50.jsonl).

الأوامر:
    run     يشغّل Answerer.ask على الأسئلة (مدفوع) ويحفظ data/eval/results/<الاسم>.jsonl
    score   القطع المطلوبة التي وصلت لمصادر الإجابة، من ملفات النتائج فقط (بلا أي طلب مدفوع)
    review  ملف نصي للتصحيح اليدوي: السؤال، والمتوقع، والقطع الناقصة، والإجابة، ومقارنة بتشغيل سابق
    grades  ملخص ملفات التصحيح اليدوي (scenario50_grades_*.json): كم «صحيح» وكم «ناقص» لكل تشغيل

التصحيح نفسه يدوي: يُقرأ ملف review ويُكتب الحكم لكل سؤال في JSON بالشكل
    {"s01": {"r4": "صحيح", "r5": "ناقص", "note": "..."}, ...}
ولا يوجد نموذج حَكَم.

أمثلة:
    python eval/eval_scenario50.py run --out scenario50_results_2026-12-11
    python eval/eval_scenario50.py score data/eval/results/scenario50_results_2026-12-10_r4.jsonl data/eval/results/scenario50_results_2026-12-11.jsonl
    python eval/eval_scenario50.py review data/eval/results/scenario50_results_2026-12-11.jsonl --base data/eval/results/scenario50_results_2026-12-10_r5.jsonl
    python eval/eval_scenario50.py grades

الكلفة: تشغيل كامل قرابة 0.55$ (1.1 سنت للسؤال، قيس 2026-12-10). الحارس --budget يوقف إطلاق
أسئلة جديدة بعد تجاوزه، وفي الطريق `--workers` أسئلة على الأكثر، فالكلفة الفعلية قد تتجاوزه قليلاً.

منقول من سكربتات الجلسة التي بنت سيناريو50 (eval_v2.py وreview_r5.py في مجلد مؤقت، 2026-12-10)،
بلا ما يعتمد على ملفات ذلك المجلد.
"""

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from scenario50_labels import HURT, LABELS, matches  # noqa: E402

QUESTIONS_FILE = ROOT / "data" / "eval" / "scenario50.jsonl"
RESULTS_DIR = ROOT / "data" / "eval" / "results"
UNIVERSITY = "KSU"


def load_rows(path: Path) -> dict[str, dict]:
    with open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return {row["id"]: row for row in rows}


def source_ids(row: dict) -> list[str]:
    return [source["chunk_id"] for source in row.get("sources", [])]


def found_pieces(row: dict, qid: str) -> dict[str, bool]:
    ids = source_ids(row)
    return {name: any(matches(c, p) for c in ids for p in patterns) for name, patterns in LABELS.get(qid, {}).items()}


# ---------------------------------------------------------------- run


def cmd_run(args: argparse.Namespace) -> None:
    import openrouter
    from answer import Answerer
    from retrieve import Retriever

    out_path = RESULTS_DIR / f"{args.out}.jsonl"
    if out_path.exists() and not args.force:
        raise SystemExit(f"{out_path.name} موجود — اختر اسماً آخر أو أضف --force")

    lock = threading.Lock()
    state = {"spent": 0.0, "rerank_calls": 0, "rerank_failed": 0}
    original_rerank = openrouter.rerank

    def counting_rerank(*call_args, **call_kwargs):
        reply = original_rerank(*call_args, **call_kwargs)
        with lock:
            state["rerank_calls"] += 1
            state["rerank_failed"] += reply is None
        return reply

    openrouter.rerank = counting_rerank
    answerer = Answerer(Retriever(use_qdrant=False))
    questions = list(load_rows(QUESTIONS_FILE).values())
    if args.ids:
        wanted = set(args.ids.split(","))
        questions = [q for q in questions if q["id"] in wanted]

    def one(question: dict) -> dict | None:
        with lock:
            if state["spent"] > args.budget:
                return None
        started = time.time()
        try:
            result = answerer.ask(question["question"], UNIVERSITY)
        except Exception as error:  # noqa: BLE001 — يُسجَّل الخطأ في النتيجة ويكمل الباقي
            return {**question, "error": repr(error), "cost": 0.0}
        row = {
            **question,
            "answer": result["answer"],
            "refused": result.get("refused"),
            "search_query": result.get("search_query"),
            "search_parts": result.get("search_parts"),
            "related": result.get("related"),
            "rerank_failed": result.get("rerank_failed"),
            "model_used": result.get("model_used"),
            "cost": result.get("cost", 0),
            "seconds": round(time.time() - started, 1),
            "sources": [
                {"n": s.get("n"), "doc": s.get("doc_title"), "label": s.get("label"), "chunk_id": s.get("chunk_id")}
                for s in result.get("sources", [])
            ],
        }
        with lock:
            state["spent"] += row["cost"] or 0.0
        return row

    started = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        rows = [row for row in pool.map(one, questions) if row]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    seconds = sorted(row.get("seconds", 0) for row in rows) or [0]
    print(
        f"{out_path.name}: {len(rows)}/{len(questions)} | errors {sum('error' in r for r in rows)} | "
        f"empty answers {sum(1 for r in rows if not (r.get('answer') or '').strip())} | "
        f"cost ${state['spent']:.4f} | rerank calls {state['rerank_calls']} failed {state['rerank_failed']} | "
        f"seconds median {seconds[len(seconds) // 2]} max {seconds[-1]} | wall {time.time() - started:.0f}s"
    )


# ---------------------------------------------------------------- score


def cmd_score(args: argparse.Namespace) -> None:
    total = sum(len(pieces) for pieces in LABELS.values())
    hurt_total = sum(len(names) for names in HURT.values())
    found = {}
    for path in args.results:
        rows = load_rows(Path(path))
        got = {qid: found_pieces(rows.get(qid, {}), qid) for qid in LABELS}
        found[path] = got
        calendar = [v for q in got.values() for n, v in q.items() if n.startswith("جدول")]
        print(
            f"{Path(path).stem}: pieces {sum(v for q in got.values() for v in q.values())}/{total} | "
            f"hurt {sum(got[q][n] for q, names in HURT.items() for n in names)}/{hurt_total} | "
            f"calendar {sum(calendar)}/{len(calendar)} | "
            f"complete {sum(all(q.values()) for q in got.values())}/{len(LABELS)}"
        )
    if len(args.results) >= 2:
        before, after = found[args.results[-2]], found[args.results[-1]]
        gained = [f"{q}|{n}" for q in LABELS for n in LABELS[q] if after[q][n] and not before[q][n]]
        lost = [f"{q}|{n}" for q in LABELS for n in LABELS[q] if before[q][n] and not after[q][n]]
        print(f"  (آخر ملفين: {Path(args.results[-1]).stem} مقابل {Path(args.results[-2]).stem})")
        print("  gained:", gained)
        print("  lost  :", lost)


# ---------------------------------------------------------------- review


def cmd_review(args: argparse.Namespace) -> None:
    questions = load_rows(QUESTIONS_FILE)
    new = load_rows(Path(args.results))
    base = load_rows(Path(args.base)) if args.base else {}
    lines = []
    for qid in sorted(questions):
        question, row = questions[qid], new.get(qid, {})
        missing = [n for n, ok in found_pieces(row, qid).items() if not ok]
        lines += [
            f"################ {qid}",
            f"Q: {question['question']}",
            f"EXPECTED: {question.get('expected_answer', '')}",
            f"PARTS: {row.get('search_parts') or '-'}",
            f"MISSING: {missing or '-'}",
        ]
        if base:
            old_ids = [c.removeprefix("ksu_") for c in source_ids(base.get(qid, {}))]
            new_ids = [c.removeprefix("ksu_") for c in source_ids(row)]
            lines.append(
                f"vs base: + {', '.join(c for c in new_ids if c not in old_ids) or '-'}"
                f" | - {', '.join(c for c in old_ids if c not in new_ids) or '-'}"
            )
        lines += [
            f"ANSWER ({row.get('cost', 0) or 0:.4f}$, {row.get('seconds')}s):",
            (row.get("answer") or row.get("error") or "").strip(),
            "",
        ]
    out_path = Path(args.out) if args.out else Path(args.results).with_suffix(".review.txt")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"{out_path}: {len(questions)} سؤالاً")


# ---------------------------------------------------------------- grades


def cmd_grades(args: argparse.Namespace) -> None:
    paths = [Path(p) for p in args.files] or sorted(RESULTS_DIR.glob("scenario50_grades_*.json"))
    for path in paths:
        grades = json.loads(path.read_text(encoding="utf-8"))
        runs = [k for k in next(iter(grades.values())) if k != "note"]
        summary = []
        for run in runs:
            counts: dict[str, int] = {}
            for grade in grades.values():
                counts[grade.get(run)] = counts.get(grade.get(run), 0) + 1
            summary.append(f"{run}: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items(), key=str)))
        print(f"{path.name}: " + " | ".join(summary))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="تشغيل مدفوع للأسئلة")
    run.add_argument("--out", required=True, help="اسم ملف النتيجة داخل data/eval/results (بلا امتداد)")
    run.add_argument("--budget", type=float, default=0.72, help="حد الإنفاق بالدولار (افتراضي 0.72)")
    run.add_argument("--workers", type=int, default=3)
    run.add_argument("--ids", help="أسئلة محددة فقط، مثل s01,s02")
    run.add_argument("--force", action="store_true", help="الكتابة فوق ملف موجود")
    run.set_defaults(func=cmd_run)

    score = commands.add_parser("score", help="القطع المطلوبة في المصادر (بلا كلفة)")
    score.add_argument("results", nargs="+", help="ملفات نتائج؛ آخر ملفين يُقارنان")
    score.set_defaults(func=cmd_score)

    review = commands.add_parser("review", help="ملف نصي للتصحيح اليدوي")
    review.add_argument("results")
    review.add_argument("--base", help="ملف نتائج سابق للمقارنة")
    review.add_argument("--out", help="مسار ملف المراجعة (افتراضياً بجانب ملف النتائج)")
    review.set_defaults(func=cmd_review)

    grades = commands.add_parser("grades", help="ملخص ملفات التصحيح اليدوي")
    grades.add_argument("files", nargs="*")
    grades.set_defaults(func=cmd_grades)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()

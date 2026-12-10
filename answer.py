"""وقت السؤال: يسترجع المقاطع المناسبة ثم يولّد الإجابة عبر OpenRouter.

خطوات السؤال الواحد:
  1. نموذج صغير يعيد كتابة السؤال بلغة اللوائح الرسمية (prompts/query_rewrite.txt)،
     فـ«ابي احول من الإنساني للعلمي» تصير «شروط التحويل من مسار الكليات الإنسانية…».
     والسؤال الطويل (فوق DECOMPOSE_MIN_CHARS) أو الذي يسأل أكثر من سؤال يُفكَّك معها إلى
     أسئلة فرعية لكل جزء منه (prompts/query_decompose.txt)؛ النموذجان يعملان معاً والبحث
     الأول يجري أثناء انتظارهما.
  2. بحث هجين (معنى وكلمات) مرتين: بسؤال الطالب كما كتبه (في المحادثة تسبقه أسئلته
     السابقة) وبصياغته الرسمية، وتُدمج النتيجتان في RERANK_CANDIDATES مرشحاً بعد فلتر المرحلة:
     سؤال الدراسات العليا لا تدخل مرشحيه لائحة البكالوريوس، وغيره لا تدخله وثائق الدراسات العليا.
  3. المرتِّب (qwen3-reranker-8b) يرتّب المرشحين بالصياغة الرسمية، وكل سؤال فرعي يرتّب مرشحيه
     وحده؛ الطلبات ترسل معاً.
  4. المقاطع المختارة: الأربعة الأولى، أو حتى عشرة للسؤال المفكَّك (أفضل ثلاثة من كل جزء
     بالتناوب ثم الأفضل في القائمة الرئيسية). ومعها المقاطع المرتبطة بها (related.py): سطر
     التقويم في بقية الفصول، والمادة التي يحيل إليها نص مقطع.
  5. نموذج الإجابة يكتبها بسؤال الطالب الأصلي مع أرقام الاستشهاد [n].

أدوات الخطوة الأولى وفلتر المرحلة والمقاطع المرتبطة مكتوبة لجامعة الملك سعود
(QUERY_TOOLS_UNIVERSITIES و RELATED_UNIVERSITIES)؛ غيرها يُبحث فيه بسؤال الطالب كما كتبه.
البحث بالسؤال الأصلي يبقى مع الصياغة: إن أخطأ النموذج في فهم السؤال لم يضع ما كان البحث سيجده
بدونها. التقويم مقطّع حدثاً حدثاً (chunk.py)، فسطر الموعد مقطع عادي يصل إليه البحث ويرفعه
المرتِّب، ثم تلحقه أسطر الحدث نفسه في الفصول الأخرى.

كل سؤال يُسجَّل بسؤاله وجوابه وكلفته في logs/requests.db (request_db.py)، وسطراً في
logs/requests.jsonl احتياطاً. الأسئلة التي فشلت تُسجَّل أيضاً مع الخطأ.
رسالة نموذج الإجابة وفحص ردها في prompt_parts.py.

التشغيل:
    python answer.py "كم إنذاراً يؤدي إلى الفصل؟" --university KSU
    from answer import Answerer;  Answerer().ask("...", university="KSU")
"""

import argparse
import hashlib
import json
import logging
import re
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import config
import openrouter
import request_db
from prompt_parts import (
    REFUSAL,
    build_prompt,
    cited_passages,
    history_messages,
    is_greeting,
    is_refusal,
    source_cards,
)
from related import RelatedPassages
from retrieve import Retriever

logger = logging.getLogger(__name__)
REQUEST_LOG = logging.getLogger("rag.requests")
# ملف SQLite للسجل؛ None حتى يُستدعى setup_request_log (فلا تكتب الاختبارات فيه)
REQUEST_DB: Path | None = None

MISSING_UNIVERSITY = "الرجاء تحديد الجامعة (KSU أو KAU) قبل السؤال."
CHINESE_JAPANESE_KOREAN = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯]")
GRADUATE_WORDS = re.compile(config.GRADUATE_WORDS)
UNDERGRADUATE_WORDS = re.compile(config.UNDERGRADUATE_WORDS)
# «1. » أو «- » أو «١) » في أول سطر التفكيك
PART_MARKER = re.compile(r"^\s*(?:[-•*]|[0-9٠-٩]+\s*[.)\-])\s*")
# علامات الاستفهام المتتالية («؟؟») سؤال واحد
QUESTION_MARKS = re.compile(r"[?؟]+")


def load_prompt(path: Path) -> str:
    if not path.exists():
        raise RuntimeError(f"ملف التعليمات {path.name} غير موجود في مجلد prompts")
    return path.read_text(encoding="utf-8").strip()


def setup_request_log(
    path: Path = config.REQUEST_LOG_FILE, db_path: Path = config.REQUEST_DB_FILE
) -> None:
    """يسجّل كل سؤال في logs/requests.db وسطراً في logs/requests.jsonl (مرة عند التشغيل)."""
    global REQUEST_DB
    REQUEST_DB = db_path
    if REQUEST_LOG.handlers:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(message)s"))
    REQUEST_LOG.addHandler(handler)
    REQUEST_LOG.setLevel(logging.INFO)
    REQUEST_LOG.propagate = False


def rerank_documents(hits: list[dict]) -> list[str]:
    return [hit["text"][: config.RERANK_TEXT_MAX] for hit in hits]


def rerank_cache_key(question: str, documents: list[str]) -> str:
    text = json.dumps([config.RERANK_MODEL, question, documents], ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def recent_turns(history: list[dict] | None) -> list[dict]:
    """آخر HISTORY_TURNS أدوار من المحادثة: تكفي لفهم سؤال المتابعة."""
    return (history or [])[-config.HISTORY_TURNS :]


def search_query(question: str, history: list[dict]) -> str:
    """نص البحث: السؤال وحده، أو أسئلة المحادثة السابقة ثم السؤال.

    سؤال المتابعة («وكم مرة أقدر أسويه؟»، «وفي الماجستير؟») لا يذكر موضوعه، فيُبحث به مع
    ما سبقه من أسئلة الطالب. إجابات المساعد لا تدخل: هي نص طويل يغلب على السؤال."""
    questions = [turn["question"] for turn in history] + [question]
    return " ".join(" ".join(text.split()) for text in questions)


def rewrite_messages(
    prompt: str, question: str, history: list[dict], university: str
) -> list[dict]:
    """رسالة نموذج الصياغة: الجامعة (لكل جامعة مصطلحاتها)، والأسئلة السابقة لسؤال المتابعة،
    ثم السؤال. إجابات المساعد لا تدخل."""
    parts = [f"الجامعة: {config.UNIVERSITY_NAMES[university]}"]
    earlier = [" ".join(turn["question"].split()) for turn in history]
    if earlier:
        parts.append("الأسئلة السابقة:\n" + "\n".join(f"- {text}" for text in earlier))
    parts.append("السؤال: " + " ".join(question.split()))
    return [
        {"role": "system", "content": prompt},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def clean_rewrite(text: str) -> str | None:
    """سطر الصياغة بلا علامات تنصيص، أو None إن جاء فارغاً أو طويلاً (أجاب بدل أن يصوغ)."""
    line = " ".join(text.split()).strip("\"'«»“” ")
    if line.startswith("السؤال:"):
        line = line.removeprefix("السؤال:").strip()
    if not line or len(line) > config.QUERY_REWRITE_MAX_CHARS:
        return None
    return line


def merge_candidates(first: list[dict], second: list[dict], limit: int) -> list[dict]:
    """يدمج نتيجتي بحث بالتناوب (الأول من first ثم من second…) بلا تكرار نص، حتى limit.

    التناوب لا الدرجات: درجات البحثين مقيسة كل منها على سؤاله فلا تُقارن مباشرة، والمرتِّب
    بعدها هو من يحدد الترتيب الفعلي؛ المهم أن يدخل أعلى ما وجده كل بحث."""
    merged = []
    seen = set()
    for index in range(max(len(first), len(second))):
        for hits in (first, second):
            if index >= len(hits):
                continue
            # النص نفسه قد يقع في وثيقتين (صفحات دليل القبول ودليل التحويل الخارجي في KAU)؛
            # كل بحث يُسقط المكرر داخله (retrieve.py)، فيُسقط هنا ما تكرر بين البحثين
            key = hits[index].get("content_hash") or hits[index]["chunk_id"]
            if key not in seen:
                seen.add(key)
                merged.append(hits[index])
    return merged[:limit]


def level_filter(text: str):
    """دالة تُبقي مقاطع مرحلة السؤال، أو None إن ذكر النص المرحلتين معاً فلا يُحذف شيء.

    النص: السؤال وصياغته، والصياغة تحمل مرحلة سؤال المتابعة («وإذا أجّلت؟» بعد سؤال عن
    الماجستير تصير «ما ضوابط تأجيل الدراسة في مرحلة الماجستير؟»)."""
    graduate = bool(GRADUATE_WORDS.search(text))
    if graduate and UNDERGRADUATE_WORDS.search(text):
        return None
    if graduate:
        return lambda hit: not hit["chunk_id"].startswith(
            config.UNDERGRADUATE_REGULATION_PREFIXES
        )
    return lambda hit: hit.get("stage") != config.GRADUATE_STAGE


def needs_decomposition(question: str) -> bool:
    """السؤال الطويل، أو القصير الذي يسأل أكثر من سؤال («هل من حقه؟ ووش أسوي الحين؟»)."""
    text = " ".join(question.split())
    return (
        len(text) > config.DECOMPOSE_MIN_CHARS
        or len(QUESTION_MARKS.findall(text)) >= config.DECOMPOSE_MIN_QUESTIONS
    )


def decomposition_parts(text: str) -> list[str]:
    """أسطر التفكيك أسئلةً نظيفة بلا ترقيم ولا تكرار، حتى DECOMPOSE_MAX_PARTS."""
    parts = []
    for line in text.splitlines():
        part = clean_rewrite(PART_MARKER.sub("", line))
        # «Output:» وما يشبهه عنوان لا سؤال
        if part and not part.endswith(":") and part not in parts:
            parts.append(part)
    return parts[: config.DECOMPOSE_MAX_PARTS]


def combine_parts(part_lists: list[list[dict]], main: list[dict], limit: int) -> list[dict]:
    """مقاطع السؤال المفكَّك: الأول من كل جزء ثم الثاني (حتى DECOMPOSE_PER_PART)، ثم تكمل
    القائمة الرئيسية حتى limit؛ النص المكرر يدخل مرة."""
    combined = []
    seen = set()

    def add(hit: dict) -> None:
        key = hit.get("content_hash") or hit["chunk_id"]
        if key not in seen and len(combined) < limit:
            seen.add(key)
            combined.append(hit)

    for rank in range(config.DECOMPOSE_PER_PART):
        for hits in part_lists:
            if rank < len(hits):
                add(hits[rank])
    for hit in main:
        add(hit)
    return combined


def order_by_reranker(candidates: list[dict], order: list[int]) -> list[dict]:
    ordered = [candidates[index] for index in order]
    for candidate in candidates:
        if candidate not in ordered:
            ordered.append(candidate)
    return ordered


class Answerer:
    def __init__(
        self,
        retriever: Retriever | None = None,
        use_reranker: bool = True,
        rerank_cache: dict | None = None,
        use_rewriter: bool | None = None,
    ) -> None:
        self.retriever = retriever or Retriever()
        self.related = RelatedPassages(self.retriever.chunks)
        self.use_reranker = use_reranker
        # None: حسب config.QUERY_REWRITE وقت الإنشاء (فتطفئه الاختبارات من tests/conftest.py)
        self.use_rewriter = config.QUERY_REWRITE if use_rewriter is None else use_rewriter
        self.system_prompt = load_prompt(config.SYSTEM_PROMPT_FILE)
        self.rewrite_prompt = (
            load_prompt(config.QUERY_REWRITE_PROMPT_FILE) if self.use_rewriter else ""
        )
        self.decompose_prompt = (
            load_prompt(config.DECOMPOSE_PROMPT_FILE) if self.use_rewriter else ""
        )
        self.rerank_cache = rerank_cache
        self.retrieve_cache = {}

    def rerank(self, question: str, candidates: list[dict]) -> tuple[list[dict] | None, float]:
        """المرشحون بترتيب المرتِّب وكلفته، أو None إن فشل فيبقى ترتيب البحث."""
        documents = rerank_documents(candidates)
        key = rerank_cache_key(question, documents)
        if self.rerank_cache is not None and key in self.rerank_cache:
            return order_by_reranker(candidates, self.rerank_cache[key]), 0.0
        try:
            reply = openrouter.rerank(config.RERANK_MODEL, question, documents)
        except RuntimeError as error:
            logger.warning("تعذّر الاتصال بالمرتِّب (%s)", error)
            return None, 0.0
        if reply is None:
            return None, 0.0
        if self.rerank_cache is not None:
            self.rerank_cache[key] = reply["order"]
        return order_by_reranker(candidates, reply["order"]), reply["cost"]

    def rewrite(
        self, question: str, history: list[dict], university: str
    ) -> tuple[str | None, float]:
        """السؤال بلغة اللوائح وكلفته، أو None إن فشل النموذج فيُبحث بالسؤال الأصلي وحده."""
        messages = rewrite_messages(self.rewrite_prompt, question, history, university)
        try:
            reply = openrouter.chat(
                config.QUERY_REWRITE_MODEL,
                messages,
                config.QUERY_REWRITE_MAX_TOKENS,
                config.QUERY_REWRITE_TEMPERATURE,
                retries=config.QUERY_REWRITE_RETRIES,
                timeout=config.QUERY_REWRITE_TIMEOUT,
                reasoning=config.QUERY_REWRITE_REASONING,
            )
        except RuntimeError as error:
            logger.warning("تعذّرت إعادة صياغة السؤال (%s) — البحث بالسؤال الأصلي", error)
            return None, 0.0
        return clean_rewrite(reply["content"]), reply["cost"]

    def decompose(
        self, question: str, history: list[dict], university: str
    ) -> tuple[list[str], float]:
        """أجزاء السؤال الطويل أسئلةً مستقلة وكلفتها؛ [] إن كان جزءاً واحداً أو فشل النموذج."""
        messages = rewrite_messages(self.decompose_prompt, question, history, university)
        try:
            reply = openrouter.chat(
                config.QUERY_REWRITE_MODEL,
                messages,
                config.DECOMPOSE_MAX_TOKENS,
                config.QUERY_REWRITE_TEMPERATURE,
                retries=config.QUERY_REWRITE_RETRIES,
                timeout=config.DECOMPOSE_TIMEOUT,
                reasoning=config.QUERY_REWRITE_REASONING,
            )
        except RuntimeError as error:
            logger.warning("تعذّر تفكيك السؤال (%s) — يُبحث به كاملاً", error)
            return [], 0.0
        parts = decomposition_parts(reply["content"])
        return (parts if len(parts) > 1 else []), reply["cost"]

    def search(self, text: str, university: str, keep) -> list[dict]:
        """أفضل RERANK_CANDIDATES مقطعاً لنص البحث من مرحلة السؤال. مع الفلتر يُطلب ضعف العدد
        ثم يُحذف ما ليس من المرحلة، فيبقى العدد كاملاً تقريباً."""
        if keep is None:
            return self.retriever.search(
                text, k=config.RERANK_CANDIDATES, university=university
            )
        hits = self.retriever.search(
            text, k=2 * config.RERANK_CANDIDATES, university=university
        )
        return [hit for hit in hits if keep(hit)][: config.RERANK_CANDIDATES]

    def run_retrieval(
        self,
        question: str,
        university: str,
        k: int,
        history: list[dict],
    ) -> dict:
        query = search_query(question, history)
        tools = university in config.QUERY_TOOLS_UNIVERSITIES
        rewrites = tools and self.use_rewriter
        with ThreadPoolExecutor(max_workers=2) as pool:
            rewriting = (
                pool.submit(self.rewrite, question, history, university) if rewrites else None
            )
            decomposing = (
                pool.submit(self.decompose, question, history, university)
                if rewrites and needs_decomposition(question)
                else None
            )
            # البحث الأول على هذا الجهاز أثناء انتظار النموذج؛ الفلتر يحتاج الصياغة فيُطبق بعدها
            width = 2 * config.RERANK_CANDIDATES if tools else config.RERANK_CANDIDATES
            original = self.retriever.search(query, k=width, university=university)
            rewritten, cost = rewriting.result() if rewriting else (None, 0.0)
            parts, decompose_cost = decomposing.result() if decomposing else ([], 0.0)
        cost += decompose_cost
        if rewritten == query:
            rewritten = None
        keep = level_filter(f"{question} {rewritten}" if rewritten else query) if tools else None

        def narrow(hits: list[dict]) -> list[dict]:
            return [hit for hit in hits if keep is None or keep(hit)][: config.RERANK_CANDIDATES]

        original = narrow(original)
        rest = original
        if rewritten:
            formal = self.search(rewritten, university, keep)
            rest = merge_candidates(formal, rest, config.RERANK_CANDIDATES)
        rerank_query = rewritten or query
        is_reranked = False
        has_rerank_failed = False
        part_lists = []
        if self.use_reranker and rest:
            # كل جزء يرتَّب مرشحيه (بحثه مع بحث السؤال الأصلي)؛ الطلبات كلها ترسل معاً
            jobs = [(rerank_query, rest)]
            for part in parts:
                candidates = merge_candidates(
                    self.search(part, university, keep), original, config.RERANK_CANDIDATES
                )
                jobs.append((part, candidates))
            with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
                results = list(pool.map(lambda job: self.rerank(*job), jobs))
            cost += sum(job_cost for _, job_cost in results)
            reranked = results[0][0]
            if reranked is None:
                has_rerank_failed = True
            else:
                rest = reranked
                is_reranked = True
                part_lists = [hits for hits, _ in results[1:] if hits]
        hits = rest[:k]
        if part_lists:
            hits = combine_parts(part_lists, rest, max(k, config.DECOMPOSE_TOP_K))
        if university in config.RELATED_UNIVERSITIES:
            hits = self.related.expand(hits)
        return {
            "hits": hits,
            "candidates": rest,
            "search_query": rewritten or (None if query == question else query),
            "search_parts": parts if part_lists else [],
            "related": [hit["chunk_id"] for hit in hits if "related_to" in hit],
            "reranked": is_reranked,
            "rerank_failed": has_rerank_failed,
            "cost": cost,
        }

    def retrieve(
        self,
        question: str,
        university: str,
        k: int = config.TOP_K,
        history: list[dict] | None = None,
    ) -> dict:
        """المقاطع المختارة ومعها المرتبطة (hits)، وكل المرشحين بترتيبهم (candidates)، ووصف ما جرى."""
        history = recent_turns(history)
        turns = tuple((turn["question"], turn["answer"]) for turn in history)
        key = (question, university, k, turns)
        if key not in self.retrieve_cache:
            if len(self.retrieve_cache) >= config.RETRIEVE_CACHE_SIZE:
                del self.retrieve_cache[list(self.retrieve_cache)[0]]
            self.retrieve_cache[key] = self.run_retrieval(
                question, university, k, history
            )
        return self.retrieve_cache[key]

    def generate_answer(
        self, question: str, hits: list[dict], history: list[dict], university: str
    ) -> dict:
        """الجواب والنموذج الذي كتبه وكلفته. إن نفد الرصيد عن Sonnet (402) يجيب qwen.

        تعليمات الإجابة لا تسمّي جامعة؛ {university} فيها يصير اسم جامعة السؤال."""
        system = self.system_prompt.replace("{university}", config.UNIVERSITY_NAMES[university])
        messages = [{"role": "system", "content": system}]
        messages += history_messages(history)
        messages.append({"role": "user", "content": build_prompt(question, hits)})
        model = config.ANSWER_MODEL
        max_tokens = config.ANSWER_MAX_TOKENS
        try:
            reply = openrouter.chat(model, messages, max_tokens, config.ANSWER_TEMPERATURE)
        except openrouter.NoCreditError:
            logger.warning(
                "رصيد OpenRouter لا يكفي لـ %s (402) — يجيب %s", model, config.FALLBACK_ANSWER_MODEL
            )
            model = config.FALLBACK_ANSWER_MODEL
            max_tokens = config.FALLBACK_MAX_TOKENS
            reply = openrouter.chat(model, messages, max_tokens, config.ANSWER_TEMPERATURE)
        cost = reply["cost"]
        if CHINESE_JAPANESE_KOREAN.search(reply["content"]):
            reply = openrouter.chat(model, messages, max_tokens, config.ANSWER_TEMPERATURE)
            cost += reply["cost"]
        return {"answer": reply["content"], "model_used": model, "cost": cost}

    def ask(
        self,
        question: str,
        university: str | None,
        k: int = config.TOP_K,
        history: list[dict] | None = None,
    ) -> dict:
        started = time.time()
        if university not in config.UNIVERSITY_NAMES:
            return {
                "answer": MISSING_UNIVERSITY,
                "sources": [],
                "grounded": True,
                "refused": True,
                "cited": [],
            }
        history = recent_turns(history)
        retrieval = self.retrieve(question, university, k, history)
        hits = retrieval["hits"]
        result = {
            "answer": REFUSAL,
            "model_used": None,
            "search_query": retrieval["search_query"],
            "search_parts": retrieval["search_parts"],
            "related": retrieval["related"],
            "grounded": True,
            "refused": True,
            "cited": [],
            "sources": [],
            "reranked": retrieval["reranked"],
            "rerank_failed": retrieval["rerank_failed"],
            "cost": retrieval["cost"],
        }
        if hits:
            try:
                generated = self.generate_answer(question, hits, history, university)
            except Exception as error:
                seconds = time.time() - started
                log_request(question, university, result, hits, len(history), seconds, error)
                raise
            cited = cited_passages(generated["answer"], len(hits))
            refused = is_refusal(generated["answer"])
            greeting = is_greeting(generated["answer"])
            result.update(
                {
                    "answer": generated["answer"],
                    "model_used": generated["model_used"],
                    "grounded": refused or greeting or bool(cited),
                    "refused": refused,
                    "greeting": greeting,
                    "cited": cited,
                    "sources": source_cards(hits),
                    "cost": retrieval["cost"] + generated["cost"],
                }
            )
        log_request(question, university, result, hits, len(history), time.time() - started)
        return result


def log_request(
    question: str,
    university: str,
    result: dict,
    hits: list[dict],
    history_turns: int,
    seconds: float,
    error: Exception | None = None,
) -> None:
    """سؤال وجوابه في requests.db وسطر في requests.jsonl. فشل الكتابة لا يوقف الإجابة."""
    record = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "university": university,
        "question": question,
        "answer": None if error else result["answer"],
        "history_turns": history_turns,
        "search_query": result["search_query"],
        # أجزاء السؤال المفكَّك (في requests.jsonl وحده؛ جدول requests.db بلا عمود لها)
        "search_parts": result.get("search_parts") or [],
        # المقاطع التي أضافها related.py (في requests.jsonl وحده كذلك)
        "related": result.get("related") or [],
        "reranked": result["reranked"],
        "rerank_failed": result["rerank_failed"],
        "chunk_ids": [hit["chunk_id"] for hit in hits],
        "model_used": result["model_used"],
        "seconds": round(seconds, 1),
        "refused": None if error else result["refused"],
        "grounded": None if error else result["grounded"],
        "cost": round(result["cost"], 6),
        "error": str(error) if error else None,
    }
    REQUEST_LOG.info(json.dumps(record, ensure_ascii=False))
    if REQUEST_DB is not None:
        try:
            request_db.save(record, REQUEST_DB)
        except sqlite3.Error:
            logger.exception("تعذّر حفظ السؤال في %s", REQUEST_DB)


def main() -> None:
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("question")
    parser.add_argument("--university", choices=list(config.UNIVERSITY_NAMES), required=True)
    parser.add_argument("-k", type=int, default=config.TOP_K)
    args = parser.parse_args()

    setup_request_log()
    result = Answerer().ask(args.question, university=args.university, k=args.k)
    print("\n" + result["answer"] + "\n")
    print("─" * 70)
    for source in result["sources"]:
        mark = "★" if source["n"] in result["cited"] else " "
        line = f"{mark} [{source['n']}] {source['chunk_id']} — {source['doc_title']}"
        if source["label"]:
            line += f" — {source['label']}"
        print(line)
    if not result["grounded"]:
        print("\n⚠ الجواب بلا استشهاد — غير مستند إلى المقاطع.")


if __name__ == "__main__":
    main()

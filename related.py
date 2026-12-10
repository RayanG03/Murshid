"""المقاطع المرتبطة بالمقاطع المختارة للإجابة، تضاف بعد المرتِّب بلا استدعاء نموذج.

1. سطر من جدول تقويم ← السطر نفسه في جداول بقية الفصول. «جدول الحركات الأكاديمية» و«التقويم
   الدراسي» فيهما جدول لكل فصل، وكل سطر مقطع وحده (chunk.py)، لأن المرتِّب يرفع السطر المنفرد
   أكثر من الأسطر المدموجة (قيس 2026-12-10). فإن سأل الطالب «متى آخر يوم للاعتذار؟» رفع المرتِّب
   سطر فصل واحد قد لا يكون فصله، والنموذج لا يعرف تاريخ اليوم. الآن يرى السطر في كل الفصول،
   فيذكر فصل الطالب إن سمّاه، وإلا كل فصل باسمه (prompts/system.txt).
2. نص يحيل إلى مادة («وتُعامل وفق ما ورد في المادة الحادية والثلاثون») ← تلك المادة، من وثيقة
   النص نفسها أو من الوثيقة التي يسميها («المادة ٢٨ من اللائحة التنظيمية للشؤون الدراسية…»).
   المرتِّب يقيس شبه المقطع بالسؤال، والمادة المحال إليها قد لا تشبهه وفيها الحكم الذي يكمل الجواب.

الروابط تُبنى مرة من مقاطع الفهرس؛ رقم المادة من معرّف مقطعها (chunk.py: art031 و exec032).
المقطع المضاف يوضع بعد المقطع الذي جرّه، وأسطر الفصول بترتيب الجدول (الأول ثم الثاني ثم
الصيفي)، ويحمل related_to بمعرّف ذلك المقطع. الحدود في config (RELATED_*).

الاستخدام:
    related = RelatedPassages(retriever.chunks)
    hits = related.expand(hits)
"""

import re
from typing import NamedTuple

import config
from arabic_text import ARABIC_DIGITS, normalize, ordinal_numbers, ordinal_phrase

CALENDAR_TYPE = "تقويم"
# حدث في سطر التقويم: «الحركة الأكاديمية: الانسحاب من الجامعة؛ البداية: …» أو «الحدث (الفصل
# الدراسي الأول): بداية الاختبارات النهائية؛ اليوم: …». السطر المدموج فيه أكثر من حدث.
CALENDAR_EVENT = re.compile(
    r"^(?:الحركة الأكاديمية|الحدث(?:\s*\([^)\n]*\))?)\s*:\s*([^؛\n]+)", re.MULTILINE
)
# اسم الفصل داخل اسم الحدث («الاختبارات النهائية للفصل الدراسي الأول») ليس من الحدث نفسه
SEMESTER_NAME = re.compile(r"(?:لل|في ال|ال)فصل(?:\s+الدراسي)?\s+(?:الأول|الثاني|الصيفي)")
PARENTHESES = re.compile(r"\([^)]*\)")

# «المادة» و«للمادة» و«بالمادة» و«والمادة» و«المادتين»، و«القاعدة التنفيذية للمادة» قبلها؛
# لا «عمادة» ولا «مادة السنة الأولى» (بلا «ال»)
ARTICLE_REFERENCE = re.compile(
    r"(?P<exec>القاعدة\s+التنفيذية\s+)?(?<![؀-ۿ])[وف]?(?:بال|لل|ال)ماد(?:ة|تين|تان)\s+"
)
# «المادة ٢٨» و«للمادة (58)» و«المادتين (٦٥ و٦٦)»
DIGIT_NUMBERS = re.compile(r"\(?\s*[0-9٠-٩]+(?:\s*[و،]\s*[0-9٠-٩]+)*\s*\)?")
DIGITS = re.compile(r"[0-9٠-٩]+")
WORD = re.compile(r"\S+")
# اسم الوثيقة بعد رقم المادة: «من اللائحة التنظيمية…» و«المنصوص عليها في اللائحة…» و«من هذه الضوابط»
DOCUMENT_NAME = re.compile(
    r"^\s*(?:من|في|المنصوص عليها في|الواردة في|الوارد في)\s+"
    r"(?P<name>(?:هذه|هذا|(?:ال)?(?:لائحة|قواعد|ضوابط|سياسة|دليل|نظام|وثيقة))[^.،؛:\n(]*)"
)
THIS_DOCUMENT = re.compile(r"^(?:هذه|هذا)(?:\s|$)")
NAME_WORDS = 12
# الوثيقة المسماة تُعرف إن اتفقت أول كلماتها مع اسمها بهذا القدر على الأقل (أو بالاسم كله
# إن كان أقصر)، ولم تشاركها وثيقة أخرى في ذلك: «اللائحة المنظمة للدراسات العليا في الجامعات»
# ← «اللائحة المنظمة للدراسات العليا والقواعد التنفيذية بجامعة الملك سعود»
NAME_MATCH_WORDS = 3
ARTICLE_ID = re.compile(r"_(art|exec)(\d{3})(?:_\d+)?(?:_p\d+)?$")


class Reference(NamedTuple):
    kind: str  # «art» المادة نفسها أو «exec» قاعدتها التنفيذية
    number: int
    document: str | None  # اسم الوثيقة كما ورد بعد الرقم، أو None للوثيقة نفسها


def passage_key(hit: dict) -> str:
    return hit.get("content_hash") or hit["chunk_id"]


def calendar_events(body: str) -> list[frozenset[str]]:
    """أحداث سطر التقويم: كلمات اسم كل حدث مطبّعةً، بلا اسم الفصل ولا ما بين القوسين."""
    events = []
    for name in CALENDAR_EVENT.findall(body):
        name = PARENTHESES.sub(" ", SEMESTER_NAME.sub(" ", name))
        words = frozenset(normalize(name.replace("*", " ").replace("/", " ")).split())
        if words and words not in events:
            events.append(words)
    return events


def same_event(first: frozenset[str], second: frozenset[str]) -> bool:
    return len(first & second) / len(first | second) >= config.RELATED_EVENT_SIMILARITY


def article_references(text: str) -> list[Reference]:
    """الإحالات إلى مواد في النص بترتيب ورودها. «المادة العلمية» و«المادة الدراسية» ليستا
    إحالة: بعدهما ليس رقماً."""
    references = []
    for match in ARTICLE_REFERENCE.finditer(text):
        kind = "exec" if match.group("exec") else "art"
        rest = text[match.end() :]
        digits = DIGIT_NUMBERS.match(rest)
        if digits:
            numbers = [int(n.translate(ARABIC_DIGITS)) for n in DIGITS.findall(digits.group())]
            end = digits.end()
        else:
            words = list(WORD.finditer(rest[:200]))
            phrase = ordinal_phrase([word.group() for word in words])
            numbers = ordinal_numbers(phrase)
            end = words[len(phrase) - 1].end() if phrase else 0
        if not numbers:
            continue
        name = DOCUMENT_NAME.match(rest[end:])
        document = " ".join(name.group("name").split()[:NAME_WORDS]) if name else None
        references += [Reference(kind, number, document) for number in numbers]
    return references


def related_copy(chunk: dict, hit: dict) -> dict:
    return {**chunk, "related_to": hit["chunk_id"]}


class RelatedPassages:
    def __init__(self, chunks: list[dict]) -> None:
        # (الجامعة، الوثيقة، art/exec، الرقم) ← مقاطع المادة (أجزاؤها) بترتيب الفهرس
        self.articles: dict[tuple, list[dict]] = {}
        # (الجامعة، الوثيقة) ← أسطر التقويم بترتيب الفهرس، ومعرّف السطر ← أحداثه
        self.calendars: dict[tuple, list[dict]] = {}
        self.events: dict[str, list[frozenset[str]]] = {}
        self.position: dict[str, int] = {}
        # الجامعة ← اسم كل وثيقة ← كلماته مطبّعة
        self.titles: dict[str, dict[str, list[str]]] = {}
        for position, chunk in enumerate(chunks):
            if chunk.get("is_stub"):
                continue
            university, title = chunk.get("university"), chunk.get("doc_title")
            self.position[chunk["chunk_id"]] = position
            self.titles.setdefault(university, {})[title] = normalize(title).split()
            article = ARTICLE_ID.search(chunk["chunk_id"])
            if article:
                key = (university, title, article.group(1), int(article.group(2)))
                self.articles.setdefault(key, []).append(chunk)
            if chunk.get("doc_type") == CALENDAR_TYPE:
                events = calendar_events(chunk.get("body") or "")
                if events:
                    self.events[chunk["chunk_id"]] = events
                    self.calendars.setdefault((university, title), []).append(chunk)

    def semester_rows(self, hit: dict) -> list[dict]:
        """سطر التقويم مع السطر نفسه في جداول الوثيقة الأخرى، بترتيب الفهرس؛ وغيره وحده."""
        events = self.events.get(hit["chunk_id"])
        if not events:
            return [hit]
        rows = [hit]
        for row in self.calendars[(hit["university"], hit["doc_title"])]:
            if row["article_label"] == hit["article_label"]:
                continue
            if any(same_event(a, b) for a in events for b in self.events[row["chunk_id"]]):
                rows.append(row)
        return sorted(rows, key=lambda row: self.position[row["chunk_id"]])

    def document_title(self, name: str | None, university: str, own: str) -> str | None:
        """الوثيقة التي تسميها الإحالة: وثيقة النص إن لم تسمِّ أو قالت «هذه اللائحة»، والوثيقة
        المطابقة إن سمّت، ووثيقة النص إن سمّتها بكلمتها الأولى وحدها («من اللائحة» داخل
        اللائحة)؛ وإلا None فلا يضاف شيء."""
        if name is None or THIS_DOCUMENT.match(name):
            return own
        words = normalize(name).split()
        matches = {}
        for title, title_words in self.titles.get(university, {}).items():
            common = 0
            for word, title_word in zip(words, title_words):
                if word != title_word:
                    break
                common += 1
            if common >= min(NAME_MATCH_WORDS, len(title_words)):
                matches[title] = common
        if matches:
            best = max(matches.values())
            titles = [title for title, common in matches.items() if common == best]
            return titles[0] if len(titles) == 1 else None
        own_words = self.titles.get(university, {}).get(own) or [""]
        return own if words[:1] == own_words[:1] else None

    def referenced_articles(self, hit: dict) -> list[list[dict]]:
        """المواد التي يحيل إليها نص المقطع، كل مادة بأجزائها؛ بلا المادة نفسها ولا الطويلة،
        ولا شيء من نص يحيل إلى أكثر من RELATED_MAX_REFERENCES مادة (قائمة لا إحالة)."""
        references = article_references(hit.get("body") or "")
        distinct = {(reference.kind, reference.number) for reference in references}
        if len(distinct) > config.RELATED_MAX_REFERENCES:
            return []
        found = []
        for reference in references:
            title = self.document_title(
                reference.document, hit.get("university"), hit.get("doc_title")
            )
            key = (hit.get("university"), title, reference.kind, reference.number)
            article = self.articles.get(key)
            if not article or len(article) > config.RELATED_ARTICLE_MAX_CHUNKS:
                continue
            if any(chunk["chunk_id"] == hit["chunk_id"] for chunk in article):
                continue
            if article not in found:
                found.append(article)
        return found

    def expand(self, hits: list[dict]) -> list[dict]:
        """المقاطع ومعها المرتبطة بها، بلا تكرار وفي حدود RELATED_MAX_ROWS و RELATED_MAX_ARTICLES."""
        seen = {passage_key(hit) for hit in hits}
        expanded = []
        rows = articles = 0
        for hit in hits:
            for row in self.semester_rows(hit):
                if row["chunk_id"] == hit["chunk_id"]:
                    expanded.append(hit)
                elif passage_key(row) not in seen and rows < config.RELATED_MAX_ROWS:
                    seen.add(passage_key(row))
                    expanded.append(related_copy(row, hit))
                    rows += 1
            for article in self.referenced_articles(hit):
                keys = [passage_key(chunk) for chunk in article]
                if articles == config.RELATED_MAX_ARTICLES or any(key in seen for key in keys):
                    continue
                seen.update(keys)
                expanded += [related_copy(chunk, hit) for chunk in article]
                articles += 1
        return expanded

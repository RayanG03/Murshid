"""تطبيع النص العربي للمقارنة، وقراءة الأعداد الترتيبية («الحادية والثلاثون» ← 31).

normalize: حذف التشكيل، وتوحيد الهمزات والياء والتاء المربوطة. يستعمله chunk.py (العناوين
العامة مثل «ملاحظة» و«تنبيه») و related.py (أسماء أحداث التقويم والوثائق). البحث اللفظي نفسه
يأخذ أوزان كلماته من bge-m3 (retrieve.py).

ONES و TENS و ordinal_numbers: أرقام المواد بالكلمات. يقرأ بها parse.py عناوين المواد
(«المادة الرابعة عشرة»)، ويقرأ بها related.py الإحالة إلى مادة داخل النص («وفق ما ورد في
المادة الحادية والثلاثون»).

الاستخدام:
    from arabic_text import normalize, ordinal_numbers
    normalize("الإنذارات") == normalize("الانذارات")
    ordinal_numbers("الخامسة والعشرون والسادسة والعشرون".split()) == [25, 26]
"""

import re

DIACRITICS = re.compile(r"[ً-ْـ]")
HAMZA_CARRIERS = re.compile(r"[إأآاؤئ]")
ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

ONES = {
    "الأولى": 1,
    "الأول": 1,
    "الحادية": 1,
    "الحادي": 1,
    "الواحدة": 1,
    "الواحد": 1,
    "الثانية": 2,
    "الثاني": 2,
    "الثالثة": 3,
    "الثالث": 3,
    "الرابعة": 4,
    "الرابع": 4,
    "الخامسة": 5,
    "الخامس": 5,
    "السادسة": 6,
    "السادس": 6,
    "السابعة": 7,
    "السابع": 7,
    "الثامنة": 8,
    "الثامن": 8,
    "التاسعة": 9,
    "التاسع": 9,
    "العاشرة": 10,
    "العاشر": 10,
}
TENS = {
    "عشرة": 10,
    "عشر": 10,
    "العشرون": 20,
    "العشرين": 20,
    "الثلاثون": 30,
    "الثلاثين": 30,
    "الأربعون": 40,
    "الأربعين": 40,
    "الخمسون": 50,
    "الخمسين": 50,
    "الستون": 60,
    "الستين": 60,
    "السبعون": 70,
    "السبعين": 70,
    "الثمانون": 80,
    "الثمانين": 80,
    "التسعون": 90,
    "التسعين": 90,
}
# علامات تلتصق بكلمة العدد: «والثلاثون.» و«(الخامسة)»
ORDINAL_PUNCTUATION = "،؛:.()"


def normalize(text: str) -> str:
    text = DIACRITICS.sub("", text).translate(ARABIC_DIGITS)
    text = HAMZA_CARRIERS.sub("ا", text)
    return text.replace("ى", "ي").replace("ة", "ه")


def ordinal_word(word: str) -> tuple[str, int] | None:
    """(«ones» أو «tens»، القيمة) لكلمة من عدد ترتيبي، بواو العطف أو بدونها؛ وإلا None."""
    word = word.strip(ORDINAL_PUNCTUATION)
    if word.startswith("و") and (word[1:] in ONES or word[1:] in TENS):
        word = word[1:]
    if word in ONES:
        return "ones", ONES[word]
    if word in TENS:
        return "tens", TENS[word]
    return None


def ordinal_phrase(words: list[str]) -> list[str]:
    """كلمات العدد الترتيبي في أول words: تقف عند أول كلمة ليست منه، أو بعد كلمة عليها
    علامة ترقيم («المادة الحادية والثلاثون. ٤. في حال…» ← الكلمتان الأوليان)."""
    phrase = []
    for word in words:
        if ordinal_word(word) is None:
            break
        phrase.append(word)
        if word[-1] in ORDINAL_PUNCTUATION:
            break
    return phrase


def ordinal_numbers(words: list[str]) -> list[int]:
    """الأعداد الترتيبية في أول words (ordinal_phrase).

    «الحادية والثلاثون» ← [31]، «الخامسة عشر» ← [15]، «الخامسة والسادسة» ← [5, 6]،
    «الخامسة والعشرون والسادسة والعشرون» ← [25, 26]. العدد الجديد يبدأ بآحاد بعد عدد له آحاد
    أو عشرات، أو بعشرات بعد عدد له عشرات.
    """
    numbers = []
    ones = tens = 0
    for word in ordinal_phrase(words):
        kind, value = ordinal_word(word)
        if (kind == "ones" and (ones or tens)) or (kind == "tens" and tens):
            numbers.append(ones + tens)
            ones = tens = 0
        if kind == "ones":
            ones = value
        else:
            tens = value
    if ones or tens:
        numbers.append(ones + tens)
    return numbers

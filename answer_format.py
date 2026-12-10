"""يحوّل نص الإجابة (Markdown) إلى HTML تعرضه الواجهة.

النموذج يكتب الجداول بـ «| عمود |» والخط العريض بـ «**…**» والنقاط بـ «- »، والواجهة كانت تعرض
النص كما هو فتظهر الرموز للطالب. يحوّلها markdown-it-py هنا، ويصير كل [1] زر مصدر.

الأمان: HTML الخام في نص النموذج مقفل (html=False)، فأي وسم يكتبه النموذج أو يتسرب من مقطع
(«<script>») يظهر نصاً عادياً. الصور مقفلة كي لا تحمّل الصفحة عنواناً من خارج الموقع، والروابط
تُفتح في تبويب جديد. markdown-it يرفض روابط javascript: وأمثالها من نفسه.

الاستخدام:
    from answer_format import answer_html
    answer_html("المعدل **4.5** [1]", {1, 2})
"""

import re

from markdown_it import MarkdownIt

CITATION = re.compile(r"\[(\d+)\]")


def build_renderer() -> MarkdownIt:
    # breaks=True: السطر الجديد المفرد يبقى سطراً جديداً، كما كانت الواجهة تعرضه (pre-line)
    renderer = MarkdownIt("commonmark", {"html": False, "breaks": True})
    renderer.enable("table")
    renderer.disable("image")
    default_link_open = renderer.renderer.rules.get("link_open")

    # قاعدة العرض تُستدعى بالمُعرِض نفسه أولاً (self)، كدوال RendererHTML
    def link_open(self, tokens, index, options, env):
        tokens[index].attrSet("target", "_blank")
        tokens[index].attrSet("rel", "noopener noreferrer")
        if default_link_open:
            return default_link_open(tokens, index, options, env)
        return self.renderToken(tokens, index, options, env)

    renderer.add_render_rule("link_open", link_open)
    return renderer


RENDERER = build_renderer()


def citation_button(match: re.Match, numbers: set[int]) -> str:
    number = int(match.group(1))
    if number not in numbers:
        return match.group(0)
    return (
        f'<button type="button" class="cite" data-ref="{number}" '
        f'aria-label="عرض المصدر {number}">{number}</button>'
    )


def answer_html(text: str, source_numbers: set[int]) -> str:
    """HTML الإجابة؛ [n] يصير زراً إن كان n رقم مصدر مُرسَل، وإلا يبقى نصاً."""
    html = RENDERER.render(text)
    return CITATION.sub(lambda match: citation_button(match, source_numbers), html)

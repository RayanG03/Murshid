"""كل إعدادات النظام في مكان واحد: النماذج، الروابط، أعداد البحث، الأوزان، الحدود، المسارات.

لا يكتب أي ملف آخر هذه القيم بنفسه، بل يستوردها من هنا. بجانب كل قيمة سبب
اختيارها، ونتيجة قياسها إن قيست.

الاستخدام:
    import config
    config.TOP_K
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
WEB_SOURCES_DIR = DATA_DIR / "web_sources"
STRUCTURED_DIR = DATA_DIR / "structured"
CHUNKS_DIR = DATA_DIR / "chunks"
INDEX_DIR = DATA_DIR / "index"
EVAL_DIR = DATA_DIR / "eval"
PROMPTS_DIR = ROOT / "prompts"
SYSTEM_PROMPT_FILE = PROMPTS_DIR / "system.txt"
WEB_DIR = ROOT / "web"
# واجهة Angular: المصدر في frontend/ والنسخة المبنية (ng build) هنا، ويخدمها app.py
FRONTEND_DIR = ROOT / "frontend"
FRONTEND_BUILD_DIR = FRONTEND_DIR / "dist" / "murshid" / "browser"
API_KEY_FILE = ROOT / "api_key.txt"
REQUEST_LOG_FILE = ROOT / "logs" / "requests.jsonl"
# سجل الأسئلة والأجوبة في SQLite (request_db.py)
REQUEST_DB_FILE = ROOT / "logs" / "requests.db"

UNIVERSITY_NAMES = {"KSU": "جامعة الملك سعود", "KAU": "جامعة الملك عبدالعزيز"}
UNDERGRADUATE_STAGE = "المرحلة الجامعية"

MAX_CHARS = 1800
# دليل بلا مواد مجموع نصه لا يتعدى هذا يبقى مقطعاً واحداً ولا يُقطّع على عناوينه (chunk.py):
# صفحة لجنة الإعفاء (1573 حرفاً) قُطّعت خمسة مقاطع ففُصلت مهام اللجنة عن مكان مراجعتها.
# نفس MAX_CHARS: ما يتسع له المقطع الواحد لا داعي لتقطيعه
WHOLE_GUIDE_MAX = MAX_CHARS
KSU_TRANSFER_MAX_CHARS = 2200
COVER_MAX = 450
STUB_MAX = 260
LEAD_MAX = 160

EMBEDDING_MODEL = "BAAI/bge-m3"
EMBEDDING_REVISION = "9a0624b896d81da7492a910ffa53731274b6cf3d"
EMBEDDING_BATCH_SIZE = 16
QUERY_BATCH_SIZE = 8

QDRANT_URL = os.environ.get("RAG_QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTIONS = {"KSU": "ksu_rules", "KAU": "kau_rules"}
QDRANT_TIMEOUT = 5

DENSE_WEIGHT = 0.6
SPARSE_WEIGHT = 0.4
SPARSE_HEAD_FILE = "sparse_linear.pt"
INDEX_FILES = {
    "chunks": "chunks.jsonl",
    "vectors": "embeddings.npy",
    "weights": "sparse_weights.json",
}
SPARSE_BATCH_SIZE = 8
QUERY_SPARSE_CACHE_SIZE = 256

# أين يُحسب متجه السؤال وأوزان كلماته: "local" على هذا الجهاز (يحتاج torch ونموذجاً
# بحجم ~2.3GB في الذاكرة)، أو "modal" على GPU في Modal (modal_embedding.py) فيبقى السيرفر خفيفاً.
EMBEDDING_BACKEND = os.environ.get("RAG_EMBEDDING_BACKEND", "local")
MODAL_APP_NAME = "murshid-embedding"
MODAL_GPU = "T4"
# دقائق خمس بلا أسئلة ثم تُطفأ الحاوية فلا يُستهلك الرصيد؛ أول سؤال بعدها ينتظر تشغيلها
MODAL_SCALEDOWN_SECONDS = 300
# أقصى مدة لطلب واحد في Modal (ثوانٍ)
MODAL_TIMEOUT = 120

TOP_K = 4
RERANK_CANDIDATES = 30
RETRIEVE_CACHE_SIZE = 64
HISTORY_TURNS = 3

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_RERANK_URL = "https://openrouter.ai/api/v1/rerank"
OPENROUTER_CREDITS_URL = "https://openrouter.ai/api/v1/credits"

ANSWER_MODEL = "deepseek/deepseek-v4.1-flash-1017"
# قرار المستخدم 2026-12-09 (كانت 0.1)
ANSWER_TEMPERATURE = 0.4
ANSWER_MAX_TOKENS = 4000
FALLBACK_ANSWER_MODEL = "qwen/qwen3-32b"
FALLBACK_MAX_TOKENS = 4000

RERANK_MODEL = "qwen/qwen3-reranker-8b"
RERANK_TEXT_MAX = 4000

# إعادة صياغة السؤال قبل البحث: سؤال الطالب العامي («ابي احول من المسار الإنساني للعلمي»)
# لا يشبه نص اللائحة الرسمي، فقد لا يدخل المقطع الصحيح أول RERANK_CANDIDATES مرشحاً ولا يراه
# المرتِّب أصلاً. نموذج صغير يكتب السؤال بلغة اللوائح، ويُبحث بالسؤال الأصلي وبصياغته معاً
# (answer.py). إن فشلت الصياغة يكمل البحث بالسؤال الأصلي وحده.
QUERY_REWRITE = True
QUERY_REWRITE_PROMPT_FILE = PROMPTS_DIR / "query_rewrite.txt"
QUERY_REWRITE_MODEL = ANSWER_MODEL
# 0.2: قليل من التنوع في اختيار الألفاظ الرسمية (قرار المستخدم 2026-12-09)؛ الصياغة قد تختلف
# قليلاً بين مرتين للسؤال نفسه، فتختلف المرشحات أحياناً
QUERY_REWRITE_TEMPERATURE = 0.2
QUERY_REWRITE_MAX_TOKENS = 400
# بلا تفكير: مع التفكير استهلك النموذج ~400 رمز قبل سطر الصياغة فانقطع الرد مرة، وأخذ 2.2 ث
# بدل 1.0 ث، وصياغته لم تكن أفضل (قيس على سؤال التحويل بين المسارات)
QUERY_REWRITE_REASONING = False
# أقصر من CHAT_TIMEOUT: الصياغة سطر واحد، والطالب ينتظر قبل أن يبدأ البحث
QUERY_REWRITE_TIMEOUT = 20
QUERY_REWRITE_RETRIES = 1
# صياغة أطول من هذا تعني أن النموذج أجاب أو شرح بدل أن يصوغ؛ تُهمل ويُبحث بالأصل
QUERY_REWRITE_MAX_CHARS = 300

# أدوات ما قبل البحث (الصياغة والتفكيك وفلتر المرحلة) مكتوبة لمصطلحات جامعة الملك سعود ووثائقها
# (قرار المستخدم 2026-12-10: التطوير على KSU وحدها). جامعة غيرها يُبحث فيها بسؤال الطالب كما كتبه.
QUERY_TOOLS_UNIVERSITIES = {"KSU"}

# تفكيك السؤال متعدد الأجزاء (prompts/query_decompose.txt): كل جزء يُبحث ويُرتَّب وحده،
# فلا يأخذ جزء واحد كل المقاعد. قيس 2026-12-10 على سيناريو50 مع الفلتر: القطع المطلوبة 74 ← 79
# من 88، والقطع الثماني التي أفسد غيابها إجابات وصلت كلها.
DECOMPOSE_PROMPT_FILE = PROMPTS_DIR / "query_decompose.txt"
# يُفكَّك السؤال الأطول من DECOMPOSE_MIN_CHARS حرفاً، والقصير إن سأل DECOMPOSE_MIN_QUESTIONS أسئلة
# فأكثر (علامات استفهام؛ «؟؟» واحدة): «هل من حقه؟ ووش أسوي الحين؟» (s46، 138 حرفاً) لم يُفكَّك فأخذ
# سؤاله الأول المقاعد الأربعة وسقطت مادة سؤاله الثاني. القصير ذو السؤال الواحد لا يُفكَّك: الأسئلة
# القديمة 114/116 بالتفكيك وبدونه، فالتفكيك له كلفة بلا فائدة
DECOMPOSE_MIN_CHARS = 150
DECOMPOSE_MIN_QUESTIONS = 2
DECOMPOSE_MAX_PARTS = 3
DECOMPOSE_MAX_TOKENS = 600
DECOMPOSE_TIMEOUT = 30
# من كل جزء أفضل DECOMPOSE_PER_PART مقاطع بالتناوب، ثم تكمل القائمة الرئيسية حتى DECOMPOSE_TOP_K؛
# السؤال غير المفكَّك يبقى TOP_K. كانت 2 و6 فسقط مقطع مطلوب من 9 أسئلة متعددة الأجزاء من 29 في
# سيناريو50، وكلها وجدها البحث وأخرجها الحد. محاكاة على درجات المرتِّب المحفوظة (2026-12-10):
# 3 و10 ← القطع المطلوبة 81 ← 87 من 88، والأسئلة المكتملة 38 ← 44 من 45، والقديمة كما هي.
# وبديل «كل مقطع درجته فوق حد» أسوأ: المرتِّب يعطي مقاطع كثيرة فوق 0.9. التشغيل الفعلي لسيناريو50
# (مع تفكيك القصير ذي السؤالين): القطع 79 ← 85 من 88، والإجابات الصحيحة 47 ← 49 من 50، وطول الإجابة
# كما هو؛ الكلفة 0.9 ← 1.1 سنت للسؤال، ووسيط الزمن 9.5 ← 11.4 ثانية
DECOMPOSE_PER_PART = 3
DECOMPOSE_TOP_K = 10

# فلتر المرحلة: لائحة البكالوريوس ولائحة الدراسات العليا فيهما مواد بالعناوين نفسها (التأجيل،
# الاعتذار، الانقطاع)، فكانت مادة المرحلة الأخرى تأخذ مقاعد المطلوبة (13 مقعداً في سيناريو50).
# سؤال يذكر الدراسات العليا تُحذف من مرشحيه لائحة البكالوريوس، وغيره تُحذف من مرشحيه وثائق
# الدراسات العليا؛ وإن ذكر المرحلتين معاً لا يُحذف شيء. قيس 2026-12-10: +4 قطع، وصفر خسائر.
GRADUATE_STAGE = "الدراسات العليا"
GRADUATE_WORDS = (
    r"ماجستير|دكتورا|دراسات عليا|الدراسات العليا|دبلوم عالي|الدبلوم العالي"
    r"|رسالة علمية|الرسالة العلمية|أطروحة|اطروحة|الزمالة"
)
UNDERGRADUATE_WORDS = r"بكالوريوس|المرحلة الجامعية"
# بادئة معرّفات مقاطع لائحة البكالوريوس (اللائحة التنظيمية للشؤون الدراسية)
UNDERGRADUATE_REGULATION_PREFIXES = ("ksu_shuun_",)

# المقاطع المرتبطة (related.py)، تضاف بعد المرتِّب بلا استدعاء نموذج: سطر التقويم ومعه السطر
# نفسه في جداول بقية الفصول، والنص الذي يحيل إلى مادة ومعه تلك المادة. سيناريو50 (2026-12-10):
# جاء سطر فصل واحد فأعطت الإجابة موعد فصل غير المقصود (s02، s05)، ونقص حكم المادة الحادية
# والثلاثين التي أحالت إليها المادة الثانية والثلاثون (s09). لـ KSU وحدها مثل أدوات ما قبل البحث.
RELATED_UNIVERSITIES = {"KSU"}
# أقصى أسطر تقويم تضاف للسؤال الواحد (السطر قصير: حدث وتاريخان)
RELATED_MAX_ROWS = 6
# أقصى مواد محال إليها تضاف للسؤال الواحد
RELATED_MAX_ARTICLES = 2
# نص يحيل إلى أكثر من هذا العدد من المواد قائمةُ إحالات (ملحق قرارات القواعد التنفيذية يذكر سبع
# عشرة مادة)، لا إحالة يكمل بها حكمه؛ فلا تُتبع إحالاته
RELATED_MAX_REFERENCES = 2
# المادة المحال إليها تضاف إن كانت مقطعين أو أقل؛ الأطول (مادة التعريفات ستة مقاطع) لا تضاف
RELATED_ARTICLE_MAX_CHUNKS = 2
# حدثان في جدولين حدث واحد إن تشابهت كلمات اسميهما بهذا القدر (Jaccard)، فلا يفرّق بينهما حرف
# («تقديم السجل الأكاديمي للفصل السابق لطلاب الجامعة الزائر» و«…لطالب الجامعة الزائر»)
RELATED_EVENT_SIMILARITY = 0.75

CHAT_TIMEOUT = 120
RERANK_TIMEOUT = 30
CREDITS_TIMEOUT = 20
CHAT_RETRIES = 2
RERANK_RETRIES = 1
RETRY_WAIT_SECONDS = 2

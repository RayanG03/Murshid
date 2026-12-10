# تدقيق الملفات غير المستخدمة — مشروع Murshid

- **التاريخ:** 2026-12-10
- **الفرع:** `main`، آخر commit: `e7b0e65` (المستودع فيه commitان فقط: `597b2c9` بتاريخ 2026-12-07 و`e7b0e65` بتاريخ 2026-12-10، فتاريخ «آخر تعديل» لكل ملف واحد من هذين التاريخين).
- **النطاق:** 380 ملفاً متتبَّعاً في git (59.1 MB)، والملفات غير المتتبَّعة والمتجاهَلة.
- **قراءة فقط:** ما حُذف ولا عُدّل ولا نُقل أي ملف في المشروع. هذا الملف هو المخرج الوحيد. ثبّتّ `vulture` و`ruff` في بيئة مؤقتة خارج المشروع، فلم يتغيّر `.venv`.

---

## 1. خريطة المشروع ونقاط الدخول

ما فيه في المستودع: `Dockerfile` ولا `docker-compose` ولا CI (`.github/`) ولا `pyproject.toml` ولا `Makefile` ولا مهام مجدولة. نقاط الدخول الفعلية:

| الدور | نقطة الدخول | ملاحظات |
|---|---|---|
| الخادم/API | `app.py` (FastAPI + uvicorn) | يشتغل محلياً عبر `run.bat`، وعلى الـ droplet عبر خدمة systemd اسمها `murshid` |
| الواجهة | `frontend/` (Angular)، ونسختها المبنية `frontend/dist/murshid/browser` | `app.py` يخدم النسخة المبنية، ونفس النسخة تنتسخ إلى `/var/www/murshid` على السيرفر |
| واجهة احتياطية | `web/` | `app.py` يربط `/static` على `web/static` **دائماً**، ويخدم `web/index.html` إذا ما وُجدت نسخة Angular مبنية |
| البناء 0: OCR | `ocr_pdf.py` | تشغيل يدوي لمرة وحدة (Datalab) |
| البناء 1: التحليل | `parse.py` ← `curated_fixes.py`، `table_fixes.py`، `arabic_text.py` | يقرأ `data/raw/` و`data/web_sources/`، ويكتب `data/structured/` و`data/{ksu,kau}/result_*.txt` |
| البناء 2: التقطيع | `chunk.py` | يقرأ `data/structured/` ويكتب `data/chunks/` |
| البناء 3: الترميز | `embedding.py` | يقرأ `data/chunks/` ويكتب `data/index/` |
| البناء 4: Qdrant | `index_qdrant.py` | و`retrieve.py` يستورد منه `point_id` وقت التشغيل |
| ترميز بعيد | `modal_embedding.py` | يُنشر على Modal (`murshid-embedding`)، و`retrieve.py` يستدعيه بالاسم إذا `RAG_EMBEDDING_BACKEND=modal` |
| أدوات سطر الأوامر | `request_db.py`، `answer.py`، `retrieve.py` | لكل واحد `__main__`، وهي في نفس الوقت وحدات يستوردها الخادم |
| التقييم | `eval/eval_retrieval.py`، `eval/eval_answers.py`، `eval/migrate_gold.py` | تشغيل يدوي |
| فحص جودة | `check_all.py` | تشغيل يدوي، وما يشير له أي ملف |
| الاختبارات | `tests/` (pytest، `pytest.ini`)، و`frontend/src/app/app.spec.ts` (vitest) | |

**سلسلة الاستيراد من الخادم:** `app.py` ← `answer`، `answer_format`، `prompt_parts`، `config` ← `openrouter`، `request_db`، `related`، `retrieve` ← `embedding`، `index_qdrant`، `arabic_text`. كل ملفات Python في الجذر توصل لها من نقطة دخول وحدة على الأقل.

**ملفات تُحمَّل بمسار نصي (وتحققت منها):** `prompts/system.txt` و`prompts/query_rewrite.txt` و`prompts/query_decompose.txt` (من `config.py`)، و`api_key.txt` (من `config.API_KEY_FILE`، ومتجاهَل في git)، و`logs/requests.{db,jsonl}`، والـ 44 وثيقة في `parse.DOCS`. طابقتُ `parse.DOCS` مع الملفات الموجودة بسكربت: **كل** ملف في `data/raw/` و`data/web_sources/` و`data/structured/` و`data/{ksu,kau}/` له مدخل في `DOCS`، وما فيه مدخل يشير لملف مفقود.

> ما احتجت أسألك عن نقاط الدخول لأن ما فيها لبس: ما فيه Docker ولا CI، والنشر (systemd + nginx) يشغّل `app.py` بس.

---

## 2. الأدوات الآلية

| الأداة | الأمر | النتيجة |
|---|---|---|
| `ruff` 0.17.6 | `ruff check --select F401,F841,F811 *.py eval tests` | **All checks passed**: ما فيه استيراد ولا متغير غير مستخدم |
| `vulture` 2.16 | `vulture *.py eval tests --min-confidence 0` | 9 نتائج، **كلها إيجابيات كاذبة** (تحت) |
| سكربت AST | كل اسم على المستوى الأعلى (دالة، صنف، ثابت) في كود الإنتاج، وكم مرة يُستخدم خارج تعريفه في كود غير الاختبارات | ما فيه ولا اسم يستخدمه الاختبارات وحدها أو ما يستخدمه أحد. الاستثناء الوحيد: دوال المسارات في `app.py` المسجَّلة بـ decorator |

نتائج `vulture` وسبب رفضها:

| الموضع | ما قاله vulture | ليش ما هو حقيقي |
|---|---|---|
| `app.py:67` `unexpected_error` | دالة غير مستخدمة 60% | مسجّلة بـ `@app.exception_handler` |
| `app.py:94` `health` | دالة غير مستخدمة 60% | `@app.get("/api/health")`، و`run.bat` ينتظرها |
| `app.py:100` `corpus` (من سكربت AST) | — | `@app.get` |
| `request_db.py:104` `row_factory` | خاصية غير مستخدمة | خاصية في `sqlite3` تقرأها المكتبة نفسها |
| `tests/conftest.py:12` `no_query_rewrite` | دالة غير مستخدمة | fixture في pytest (autouse) |
| `tests/test_chunk_ids.py:15`، `tests/test_segmentation.py:25` `split_every_guide` | دالة غير مستخدمة | fixtures في pytest |
| `tests/test_query_rewrite.py:64`، `tests/test_retrieval_flow.py:82` `kwargs` | متغير غير مستخدم 100% | توقيع دالة وهمية (fake) لازم يستقبل الوسائط، فهذا مقصود |

**الخلاصة:** كود Python نظيف، وأغلب الظن بسبب التنظيف الموثّق في `docs/cleanup_report_2026-09-29.md`. اللي فعلاً ما يُستخدم أغلبه **ملفات بيانات وتقارير**، مو كود.

---

## 3. التصنيف

الأعمدة: المسار | الحجم | آخر تعديل + رسالة الـ commit | الدليل | الثقة.
للاختصار: **C1** = `597b2c9 2026-12-07 Initial commit: Murshid university regulations assistant`، و**C2** = `e7b0e65 2026-12-10 Improve KSU retrieval and answers, add scenario50 evaluation`.

### 3.1 SAFE TO DELETE

| المسار | الحجم | آخر تعديل | الدليل | الثقة |
|---|---|---|---|---|
| `web/static/ksu_wordmark.png` | 26,381 B | C1 | ما يشير له `web/index.html` ولا `web/static/app.js` ولا `web/static/app.css` ولا `frontend/src` ولا `docs/` ولا أي ملف بالمشروع. باقي صور `web/static` (`kau_logo.png` و`ksu_emblem.png`) يستخدمها `app.js`. نظرياً تقدر توصله بالرابط `/static/ksu_wordmark.png`، لكن ما فيه صفحة تربطه | عالية |
| `data/eval/results/~$scenario50_qa.xlsx` *(غير متتبَّع)* | 165 B | ما دخل git (تاريخ الملف 2026-12-10 00:58) | ملف قفل يكتبه Excel لما يكون `scenario50_qa.xlsx` مفتوح، أو بقايا إغلاق غير سليم. **ما ينحذف بـ `git rm`**؛ سكّر Excel ويختفي لحاله، أو احذفه يدوياً | عالية |

### 3.2 LIKELY UNUSED

| المسار | الحجم | آخر تعديل | الدليل | الثقة |
|---|---|---|---|---|
| `check_all.py` | 3,214 B | C1 | سكربت فحص يدوي: يدوّر على أخطاء OCR في `data/{ksu,kau}/result_*.txt`. ما يستورده أي ملف، ولا يذكره أي مستند أو `run.bat` أو اختبار. ما تغيّر من أول commit مع إن `parse.py` تغيّر كثير. ممكن لسه تستخدمه يدوياً | متوسطة |
| `prompts/query_rewrite.before_2026-12-09.txt` *(غير متتبَّع)* | 2,699 B | ما دخل git (2026-12-09 22:36) | نسخة قديمة من `prompts/query_rewrite.txt`، و`config.QUERY_REWRITE_PROMPT_FILE` يشير للجديد. ما يشير لها أي ملف. **تنبيه:** لأنها برا git، حذفها **ما يتراجع عنه**، وهي النسخة الوحيدة من الـ prompt القديم (`query_rewrite.txt` ما كان موجود في C1). إذا تبيها للمقارنة، سوّ لها commit أو انقلها لـ `docs/` | متوسطة |
| `frontend/AGENTS.md` | 2,907 B | C1 | إرشادات عامة لأدوات الذكاء الاصطناعي يولّدها Angular CLI ("You are an expert in TypeScript, Angular…"). ما يستخدمها البناء (`angular.json`) ولا التشغيل، لكن قد تقرأها أدوات زي Codex | منخفضة |
| `.claude/launch.json` *(غير متتبَّع)* | 341 B | ما دخل git (2026-12-09) | إعداد معاينة يشغّل `serve_8001.py` من scratchpad جلسة Claude سابقة (`…/s/522732593541/scratchpad/`)، مو من المشروع. ينكسر أول ما تنظَّف المجلدات المؤقتة | متوسطة |

### 3.3 NEEDS REVIEW (اختبارات، تقييم، بيانات، مستندات: ما أعتبرها آمنة بدون تأكيدك)

#### أ. سكربتات التقييم

| المسار | الحجم | آخر تعديل | الدليل | الثقة أنه غير مستخدم | توصية |
|---|---|---|---|---|---|
| `eval/eval_retrieval.py` | 13,232 B | C1 | `eval_answers.py` يستورده، و`docs/pipeline.md` يوثّقه، و`QUESTION_SETS` فيه يشير لملفات أسئلة موجودة | منخفضة | إبقاء |
| `eval/eval_answers.py` | 7,696 B | C1 | يوثّقه `docs/pipeline.md` و`docs/fresh50_test_2026-09-29.md` | منخفضة | إبقاء |
| `eval/migrate_gold.py` | 6,231 B | C1 | أداة لمرة وحدة: تنقل معرّفات المقاطع الذهبية بعد إعادة التقطيع. يذكرها `docs/cleanup_report_2026-09-29.md` بس. تحتاج تُشغَّل من جديد إذا تغيّر التقطيع | متوسطة | إبقاء إذا لسه تعيد التقطيع |

> **تحديث (بعد التدقيق):** سكربت `scenario50` الأصلي كان في scratchpad جلسة سابقة (`eval_v2.py`، `labels50.py`، `review_r5.py`)، ونُقل إلى `eval/eval_scenario50.py` و`eval/scenario50_labels.py`. أمر `score` فيه يطلع نفس أرقام السكربت الأصلي بالضبط على r1–r5.

#### ب. ملفات أسئلة التقييم (`data/eval/`)

| المسار | الحجم | آخر تعديل | الدليل | الثقة أنه غير مستخدم |
|---|---|---|---|---|
| `data/eval/test_questions_50.jsonl`، `test_questions_new50.jsonl`، `questions.jsonl`، `student_questions.jsonl`، `mixed50.jsonl`، `fresh50.jsonl`، `colleges20.jsonl`، `grad_diploma27.jsonl` (8 ملفات) | 179,382 B | C1 | **مستخدمة**: كلها في `QUESTION_SETS` (`eval/eval_retrieval.py:36-41`)، وأربعة منها في `eval/migrate_gold.py` | ← **KEEP** |
| `data/eval/scenario50.jsonl` | 46,449 B | C2 | ما يشير لها أي سكربت في المستودع، **لكنها مجموعة التقييم الحالية** اللي قيست عليها قرارات `config.py` (التعليقات تذكر «سيناريو50» بالعربي) | منخفضة جداً، **إبقاء** |
| `data/eval/rag_new50_sonnet.jsonl` + `.md`، `data/eval/rag_test50_sonnet.jsonl` + `.md` | 251,527 B (4 ملفات) | C1 | ما يشير لها أي كود ولا مستند. نتائج تشغيل قديم بنموذج Sonnet (فيها `expected` و`answer`)، والنموذج الحالي `deepseek/deepseek-v4.1-flash-1017` | عالية |
| `data/eval/deepseek_1017/` (`answer_key.json`، `answers_deepseek.jsonl`، `answers_with_sources.xlsx`، `questions_original_results.jsonl`) | 1,285,812 B | C1 | ما يشير لها أي ملف. مقارنة لمرة وحدة لنموذج DeepSeek | عالية |
| `data/eval/gold_mapping_phase5.json` + `gold_mapping_phase5_review.md` | 32,824 B | C1 | يذكرها `docs/cleanup_report_2026-09-29.md` بس، وهي سجل لنقل المعرّفات الذهبية في «المرحلة 5» | عالية |
| `data/eval/colleges20_gold_old492.json` | 1,440 B | C1 | يذكرها `docs/colleges20_test_2026-10-08.md` بس، وهي معرّفات ذهبية لتقطيع قديم (492) | عالية |

#### ج. نتائج التقييم (`data/eval/results/`): 110 ملفات، 4,619,829 B

كل الملفات **مخرجات** تشغيلات سابقة، وما يقرأ منها أي كود إلا وقت ما تمرر `--compare` أو `--diff` لـ `eval_retrieval.py` بنفسك. القائمة الكاملة ملف ملف في **الملحق أ**. الملخص:

| المجموعة | الملفات | الحجم | الدليل | الثقة أنه غير مستخدم |
|---|---|---|---|---|
| `scenario50_*_2026-12-10*` (5 تشغيلات r1 إلى r5، نتائج + درجات) | 10 | ~1.4 MB | C2. أحدث قياس، ويستشهد بأرقامه `config.py` | منخفضة، **إبقاء** |
| `scenario50_results.jsonl` (بدون تاريخ) | 1 | 172,798 B | C2. يختلف عن كل النسخ المؤرخة (hash مختلف)، فغالباً تشغيل أقدم. ما يشير له شي | متوسطة |
| `scenario50_qa.xlsx`، `scenario50_report.xlsx` | 2 | 68,370 B | C2. تقارير Excel للمراجعة البشرية. `scenario50_qa.xlsx` **مفتوح حالياً في Excel** (فيه ملف قفل) | منخفضة |
| `prompt_clean*`، `prompt_fix3_*`، `prompt_final_n08_m06`، `answers_prompt_clean_part1*` (تجارب حرارة وصياغة) | 31 | ~214 KB | C1. ما يشير لها أي مستند | عالية |
| `answers_*` المذكورة في `docs/*.md` (fresh50، colleges20، calendar_table، chunking_v2، all/rest/subset، probe) | ~22 | — | مستندات التقارير تستشهد بها. حذفها يكسر روابط التقارير | منخفضة |
| تشغيلات استرجاع (`*_rerank.json/.md`، `*_norerank.*`، `c25_other`، `c30_all`، `grad27_retrieval`، `exec_titles_rerank`، `final_*`) | ~32 | ~1.2 MB | C1. أغلبها ما يشير له شي. `baseline_norerank` مذكور كمثال في docstring `eval_retrieval.py` بس | عالية لغير المذكور |
| `codeagent66_on_ours.*`، `history_smoke.json`، `answers_grad27.*` | 5 | — | C1. ما يشير لها شي | عالية |

#### د. بيانات المصادر والفهرس

| المسار | الحجم | آخر تعديل | الدليل | الثقة أنه غير مستخدم |
|---|---|---|---|---|
| `data/source_pdfs/kau/diploma_evening_hafr.pdf` | 1,736,439 B | C1 | **ما له أي مرجع**: مو في `ocr_pdf.PDFS` ولا `parse.DOCS` ولا أي مستند، وما له ملف مقابل في `data/raw/kau/`. وثيقة KAU، وKAU برا نطاق العمل الحالي | عالية |
| `data/source_pdfs/ocr/*.json` (5 ملفات) | 522,885 B | C1 | `ocr_pdf.py` **يكتبها بس وما يقرأها** (يتخطى التحويل لو ملف `data/raw/` موجود، مو ملف JSON). أرشيف لاستجابة Datalab المدفوعة (2.31$)، وفيه الصفحات والجودة والتكلفة | متوسطة (للأرشيف) |
| باقي `data/source_pdfs/{ksu,kau}/*.pdf` (9 ملفات) | 33,936,428 B | C1 / C2 | خمسة مذكورة في `ocr_pdf.PDFS`، وأربعة KSU مذكورة في تعليق `parse.py:332-333` (نُسخت يدوياً). هي **أصل** نصوص `data/raw/`. ما يقرأها التشغيل، لكنها مرجع المصدر | منخفضة، **إبقاء** |
| `data/ksu/result_*.txt` (30) و`data/kau/result_*.txt` (14) | 1,236,090 B | C1 / C2 | `parse.py` يكتبها «للمراجعة البشرية»، وما يقرأها من البايبلاين إلا `check_all.py`. **لكن** `parse.py:1290` يكتب فيها بدون `mkdir`، فحذف المجلدات **يكسر `parse.py`** | منخفضة، **إبقاء** |
| `data/chunks/{ksu,kau}.jsonl` ⇄ `data/index/{ksu,kau}/chunks.jsonl` | 3.53 MB + نفس الحجم تقريباً | C2 | **شبه متطابقة** (نفس الحقول، وفرق ~600 بايت). كلها مستخدمة: الأولى مدخل `embedding.py`، والثانية يقرأها `retrieve.py` وقت التشغيل ويتحقق من `sha256` في `manifest.json` | ← **KEEP** |
| `data/index/kau/*` | 4.45 MB | C2 | الخادم لسه يدعم KAU (`config.UNIVERSITY_NAMES`، والواجهة تختارها). حذفها يعطّل KAU | ← **KEEP** |

#### هـ. المستندات (`docs/`): 10 ملفات، 148,327 B

| المسار | الحجم | آخر تعديل | الدليل |
|---|---|---|---|
| `docs/pipeline.md` | 17,775 B | C1 | **قديم**: يقول الفرع `master` والحالة 2026-10-24، ونموذج الإجابة `anthropic/claude-sonnet-5` بحرارة 0.1، والمرتِّب على «أول 25». الحالي في `config.py`: `deepseek/deepseek-v4.1-flash-1017` بحرارة 0.4، و`RERANK_CANDIDATES = 30`، ومعهم الصياغة والتفكيك و`related.py`. مرجع مهم، لكنه **يحتاج تحديث** مو حذف |
| `docs/cleanup_report_2026-09-29.md`، `fresh50_test_2026-09-29.md`، `calendar_table_2026-09-30.md`، `small_units_report_2026-10-05.md`، `gold_remap_2026-10-06.md`، `ocr_fixes_review_2026-10-06.md`، `colleges20_test_2026-10-08.md`، `gold_remap_2026-10-10.md` | 119,569 B | C1 | تقارير تاريخية لقرارات سابقة، وتشير لملفات في `data/eval/results/`. ما يقرأها كود |
| `docs/ksu_sources_2026-12-09.md` | 10,993 B | C2 | حديث، ويوثّق مصادر KSU الجديدة |

#### و. الواجهة والاختبارات

| المسار | الحجم | آخر تعديل | الدليل | التوصية |
|---|---|---|---|---|
| `frontend/dist/murshid/` (9 ملفات) | 341,103 B | C2 | مخرجات بناء داخل git. **مستخدمة**: `app.py` يخدمها، و`run.bat` يتحقق منها، والنشر ينسخها لـ `/var/www/murshid` | KEEP (لكن شوف المخاطر) |
| `frontend/src/app/app.spec.ts` | — | C1 | اختبار vitest معدَّل (مو الافتراضي)، ويتحقق من اختيار الجامعة | KEEP |
| `tests/*.py` (16 ملف) | — | C1 / C2 | كلها تستورد كود حي | KEEP |
| `web/` (ما عدا `ksu_wordmark.png`) | 92,834 B | C1 | واجهة احتياطية. **`app.py:33` يربط `web/static` دائماً**، فلو انحذف المجلد ما يقوم الخادم (`StaticFiles` يرمي خطأ إذا المجلد مفقود) | KEEP |

### 3.4 KEEP (تستخدمه شيفرة حية)

ملفات Python في الجذر ما عدا `check_all.py` (18 ملف)، و`prompts/system.txt` و`query_rewrite.txt` و`query_decompose.txt`، و`data/raw/**` و`data/web_sources/**` (44 ملف، كلها في `parse.DOCS`)، و`data/structured/*.json` (44)، و`data/chunks/`، و`data/index/**`، وملفات الأسئلة الثمانية في `QUESTION_SETS`، و`frontend/` (المصدر والإعدادات و`package*.json` و`public/`)، و`web/`، و`tests/`، و`requirements*.txt`، و`run.bat`، و`pytest.ini`، و`.gitattributes`، و`.gitignore`.

---

## 4. دوال/أصناف غير مستخدمة داخل ملفات مستخدمة

**ما فيه شي حقيقي.** `ruff` (F401/F841/F811) نظيف، و`vulture` حتى بأقل ثقة ما طلّع إلا الإيجابيات الكاذبة في القسم 2، وسكربت AST ما لقى ولا اسم على المستوى الأعلى ما يستخدمه كود الإنتاج. والثوابت في `config.py` كلها مستخدمة.

---

## 5. الاعتماديات (`requirements*.txt`)

| الحزمة | الملف | الاستيراد المباشر | الحكم | الثقة |
|---|---|---|---|---|
| `starlette` | الاثنين | لا | اعتمادية تابعة لـ `fastapi`، ومثبّتة عمداً لإعادة الإنتاج | منخفضة (لا تحذفها) |
| `transformers`، `tokenizers`، `safetensors` | `requirements.txt` | لا | تابعة لـ `sentence-transformers`، ومثبّتة عمداً | منخفضة (لا تحذفها) |
| `httpx` | `requirements-server.txt` | **ما يستورده كود الخادم**. يستورده `ocr_pdf.py` بس، وهذا أداة بناء محلية | احتمال إزالته من ملف السيرفر، لكنه ينزل على أي حال كاعتمادية لـ `qdrant-client`، فالفائدة صفر | منخفضة |
| `qdrant-client` | `requirements-server.txt` | `retrieve.py` | **لازم** حتى لو ما فيه Qdrant على السيرفر: `Retriever.connect_qdrant()` يستورده بدون شرط، وبعدها يرجع للملفات | KEEP |
| `beautifulsoup4`، `lxml` | `requirements.txt` | `parse.py` (و`lxml` عبر `find_spec`) | بناء فقط، ومكانها الصحيح `requirements.txt` | KEEP |
| `pytest` | `requirements.txt` | `tests/` | أداة تطوير | KEEP |
| الباقي (`fastapi`، `uvicorn`، `pydantic`، `numpy`، `sentence-transformers`، `huggingface_hub`، `torch`، `markdown-it-py`، `modal`) | — | نعم | KEEP | — |

ما فيه حزمة مستوردة وناقصة من ملفات المتطلبات.

---

## 6. ملفات مكررة أو شبه مكررة

| المجموعة | الملفات | الحكم |
|---|---|---|
| prompt قديم وجديد | `prompts/query_rewrite.before_2026-12-09.txt` ⇄ `prompts/query_rewrite.txt` | القديم غير مستخدم (القسم 3.2) |
| المقاطع | `data/chunks/*.jsonl` ⇄ `data/index/*/chunks.jsonl` | شبه متطابقة، والاثنين لازمين (مدخل ومخرج `embedding.py`) |
| نص المراجعة والـ JSON | `data/{ksu,kau}/result_*.txt` ⇄ `data/structured/*.json` | نفس المحتوى بصيغتين؛ النص للبشر وتكتبه `parse.py` |
| نتائج scenario50 | `scenario50_results.jsonl` ⇄ `scenario50_results_2026-12-10{,_r2..r5}.jsonl` | النسخة بدون تاريخ أقدم وتختلف عن الخمس |
| صور متطابقة (نفس SHA1) | `kau_logo.png` ×3، `ksu_emblem.png` ×3 (في `web/static/` و`frontend/public/` و`frontend/dist/…/browser/`)، و`favicon.svg`/`favicon.ico` ×2 | مقصود: كل واجهة لها نسختها، ونسخة `dist` تنتج من البناء |
| واجهتان | `web/` (قديمة) ⇄ `frontend/` (Angular) | `web/` احتياطية ومربوطة في `app.py`. لو قررت تستغني عنها لازم تعدّل `app.py:33` و`app.py:82-91` أول |
| تقارير متتالية | `docs/gold_remap_2026-10-06.md` ⇄ `docs/gold_remap_2026-10-10.md` | تقريران لعمليتين مختلفتين، مو تكرار |

---

## 7. الملفات والمجلدات الكبيرة

| المسار | الحجم | الملفات | متتبَّع؟ |
|---|---|---|---|
| `.venv/` | 1,088.1 MB | 39,248 | لا (متجاهَل) |
| `frontend/node_modules/` | 207.9 MB | 19,992 | لا (متجاهَل) |
| `.git/` | 154.6 MB | 225 | — (حجم كبير لمستودع فيه commitان؛ أغلبه نسخ الـ PDF وملفات الفهرس الثنائية في الـ commitين) |
| `data/source_pdfs/` | 34.5 MB | 15 | نعم (**58% من حجم المستودع المتتبَّع**) |
| ← `data/source_pdfs/kau/grad_dalil_1448.pdf` | 9.26 MB | | |
| ← `data/source_pdfs/kau/diploma_online_1448.pdf` | 6.73 MB | | |
| ← `data/source_pdfs/ksu/housing_residency_summary.pdf` | 6.19 MB | | |
| ← `data/source_pdfs/ksu/assessment_policy_1447.pdf` | 5.48 MB | | |
| ← `data/source_pdfs/ksu/dress_code.pdf` | 2.26 MB | | |
| ← `data/source_pdfs/kau/diploma_evening_hafr.pdf` | 1.74 MB | | (بدون مرجع) |
| `data/index/` | 9.61 MB | 7 | نعم (`embeddings.npy` 2.5 + 2.3 MB، و`sparse_weights.json` 0.8 + 0.8 MB) |
| `data/eval/results/` | 4.41 MB | 110 | نعم |
| `data/chunks/` | 3.53 MB | 2 | نعم |
| `data/structured/` | 1.49 MB | 44 | نعم |
| `data/raw/` + `data/web_sources/` | 1.34 MB | 44 | نعم |
| `data/eval/deepseek_1017/` | 1.23 MB | 4 | نعم |
| `data/{ksu,kau}/` | 1.18 MB | 44 | نعم |
| `frontend/.angular/` | 1.1 MB | 4 | لا (كاش) |
| `frontend/dist/` | 0.33 MB | 9 | نعم |
| `frontend/package-lock.json` | 0.26 MB | 1 | نعم |
| `logs/` | 0.16 MB | 2 | لا (متجاهَل، ويستخدمه الخادم) |

---

## 8. ملخص التصنيفات

| التصنيف | العدد | الحجم الإجمالي |
|---|---|---|
| SAFE TO DELETE | 2 (1 متتبَّع + 1 غير متتبَّع) | 26,546 B (~26 KB) |
| LIKELY UNUSED | 4 (2 متتبَّعة + 2 غير متتبَّعة) | 9,161 B (~9 KB) |
| NEEDS REVIEW: احتمال عدم الاستخدام عالٍ (`diploma_evening_hafr.pdf`، `deepseek_1017/`، `rag_*_sonnet.*`، `gold_mapping_phase5*`، `colleges20_gold_old492.json`، 62 ملف نتائج ما يشير لها شي) | 74 | 4,936,656 B (~4.7 MB) |
| NEEDS REVIEW: الباقي (سكربتات التقييم الثلاثة، `scenario50.jsonl` ونتائجه الـ 13، النتائج الـ 35 المذكورة في `docs/`، أرشيف OCR، `docs/`، `result_*.txt` الـ 44، ملفات PDF التسعة المرجعية) | 120 | 38,908,553 B (~37.1 MB) |
| KEEP (متتبَّعة) | 183 | 18,133,649 B (~17.3 MB) |

> كل الملفات القابلة للحذف بأمان مجموعها ~26 KB. الكسب الحقيقي في الحجم يجي من قرارات تحتاج تأكيدك: ملفات الـ PDF (34.5 MB)، ونتائج التقييم القديمة (~4 MB)، و`deepseek_1017/` (1.2 MB).

---

## 9. أوامر الحذف (SAFE TO DELETE فقط، لتشغيلها بنفسك بعد المراجعة)

```powershell
git rm "web/static/ksu_wordmark.png"
```

الملف الثاني في SAFE TO DELETE غير متتبَّع، فـ `git rm` ما ينفع معه. سكّر `scenario50_qa.xlsx` من Excel ويختفي ملف القفل لحاله. وإذا بقي:

```powershell
Remove-Item -LiteralPath 'data/eval/results/~$scenario50_qa.xlsx'
```

---

## 10. مخاطر لاحظتها

1. ~~**سكربت scenario50 مو في المستودع.**~~ **انحلّت:** صار في `eval/eval_scenario50.py` (أوامره run وscore وreview وgrades)، والقطع المطلوبة في `eval/scenario50_labels.py`. التصحيح نفسه (`scenario50_grades_*.json`) كان يدوي، وهذا ما يتغيّر.
2. **`web/` شكلها قديمة بس حذفها يطيّح الخادم.** `app.py:33` يسوي `app.mount("/static", StaticFiles(directory=config.WEB_DIR / "static"))` بدون شرط، و`StaticFiles` يرمي خطأ وقت التشغيل إذا المجلد مفقود.
3. **`data/{ksu,kau}/result_*.txt` شكلها مخرجات لا تُقرأ، لكن حذف المجلدين يكسر `parse.py`.** `write_outputs()` (`parse.py:1290`) يكتب فيها بدون `mkdir`. والاسم محفوظ داخل كل JSON في `source_file`، و`chunk.py:509` ينقله لكل مقطع.
4. **`docs/pipeline.md` قديم.** النموذج والحرارة والفرع وعدد المرشحين كلها غلط حالياً. وبما إن المشرف ممكن يسأل عن البايبلاين، الأفضل تحدّثه بدل ما تعتمد عليه.
5. **`frontend/dist/` داخل git.** النشر يعتمد عليه (`git pull` ثم نسخه لـ `/var/www/murshid`). لو نسيت `npm run build` قبل الـ commit يتأخر عن `frontend/src`، وكل بناء يضيف ملفات JS بأسماء hash جديدة لتاريخ git (C2 حذف `main-VSIT7YTC.js` وأضاف `main-WKOJ7C54.js`).
6. **`scenario50_qa.xlsx` مفتوح في Excel** (فيه ملف قفل). لا تسوي `git add` ولا commit له وهو مفتوح.
7. **`prompts/query_rewrite.before_2026-12-09.txt` برا git.** لو تبي تحتفظ بتاريخ الـ prompts، هذي النسخة الوحيدة من الـ prompt القديم.
8. **`.claude/launch.json` يشير لسكربت في scratchpad جلسة ثانية** (`serve_8001.py`). بينكسر أول ما تتنظف المجلدات المؤقتة.
9. **ملفات المفاتيح:** `api_key.txt` موجود ومتجاهَل في `.gitignore`، وما هو متتبَّع، وهذا صح. `datalab_key.txt` متجاهَل ومو موجود أصلاً، فـ `ocr_pdf.py` يحتاج `DATALAB_API_KEY` لو انشغّل.
10. **`.git` حجمه 154.6 MB** مع إن المتتبَّع 59 MB. حذف PDFs من الـ working tree **ما يصغّر** المستودع لأنها باقية في الـ commits، فالتصغير الحقيقي يحتاج إعادة كتابة التاريخ، وهذا ما أنصح فيه على مستودع النشر.

---

## الملحق أ: كل ملفات `data/eval/results/` و`data/eval/deepseek_1017/`

التصنيف لكلها: **NEEDS REVIEW**. عمود «المرجع» يبيّن أي مستند أو سكربت يذكر اسم الملف؛ «لا شيء» معناه ما يذكره أحد.

| المسار | الحجم (B) | آخر تعديل — رسالة الـ commit | المرجع |
|---|---|---|---|
| `data/eval/deepseek_1017/answer_key.json` | 118,864 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/deepseek_1017/answers_deepseek.jsonl` | 967,204 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/deepseek_1017/answers_with_sources.xlsx` | 66,678 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/deepseek_1017/questions_original_results.jsonl` | 133,066 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/answers_all.jsonl` | 141,465 | 2026-12-07 — Initial commit: Murshid university regulations assistant | `docs/cleanup_report_2026-09-29.md` |
| `data/eval/results/answers_all_grades.json` | 9,182 | 2026-12-07 — Initial commit: Murshid university regulations assistant | `docs/cleanup_report_2026-09-29.md` |
| `data/eval/results/answers_calendar_table.jsonl` | 27,093 | 2026-12-07 — Initial commit: Murshid university regulations assistant | `docs/calendar_table_2026-09-30.md` |
| `data/eval/results/answers_calendar_table.md` | 22,861 | 2026-12-07 — Initial commit: Murshid university regulations assistant | `docs/calendar_table_2026-09-30.md` |
| `data/eval/results/answers_chunking_v2.jsonl` | 142,094 | 2026-12-07 — Initial commit: Murshid university regulations assistant | `docs/pipeline.md` |
| `data/eval/results/answers_chunking_v2.md` | 124,839 | 2026-12-07 — Initial commit: Murshid university regulations assistant | `docs/pipeline.md` |
| `data/eval/results/answers_chunking_v2_grades.json` | 9,621 | 2026-12-07 — Initial commit: Murshid university regulations assistant | `docs/pipeline.md` |
| `data/eval/results/answers_colleges20.jsonl` | 28,291 | 2026-12-07 — Initial commit: Murshid university regulations assistant | `docs/colleges20_test_2026-10-08.md` |
| `data/eval/results/answers_colleges20.md` | 24,496 | 2026-12-07 — Initial commit: Murshid university regulations assistant | `docs/colleges20_test_2026-10-08.md` |
| `data/eval/results/answers_colleges20_grades.json` | 1,751 | 2026-12-07 — Initial commit: Murshid university regulations assistant | `docs/colleges20_test_2026-10-08.md` |
| `data/eval/results/answers_colleges20_old492.jsonl` | 26,293 | 2026-12-07 — Initial commit: Murshid university regulations assistant | `docs/colleges20_test_2026-10-08.md` |
| `data/eval/results/answers_colleges20_old492.md` | 22,508 | 2026-12-07 — Initial commit: Murshid university regulations assistant | `docs/colleges20_test_2026-10-08.md` |
| `data/eval/results/answers_colleges20_old492_grades.json` | 2,544 | 2026-12-07 — Initial commit: Murshid university regulations assistant | `docs/colleges20_test_2026-10-08.md` |
| `data/eval/results/answers_fresh50.jsonl` | 95,084 | 2026-12-07 — Initial commit: Murshid university regulations assistant | `docs/fresh50_test_2026-09-29.md` |
| `data/eval/results/answers_fresh50.md` | 88,063 | 2026-12-07 — Initial commit: Murshid university regulations assistant | `docs/fresh50_test_2026-09-29.md` |
| `data/eval/results/answers_fresh50_final.jsonl` | 93,833 | 2026-12-07 — Initial commit: Murshid university regulations assistant | `docs/fresh50_test_2026-09-29.md` |
| `data/eval/results/answers_fresh50_final.md` | 86,125 | 2026-12-07 — Initial commit: Murshid university regulations assistant | `docs/fresh50_test_2026-09-29.md` |
| `data/eval/results/answers_fresh50_final_grades.json` | 6,062 | 2026-12-07 — Initial commit: Murshid university regulations assistant | `docs/fresh50_test_2026-09-29.md` |
| `data/eval/results/answers_fresh50_grades.json` | 6,727 | 2026-12-07 — Initial commit: Murshid university regulations assistant | `docs/fresh50_test_2026-09-29.md` |
| `data/eval/results/answers_grad27.jsonl` | 42,704 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/answers_grad27.md` | 37,682 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/answers_probe.jsonl` | 3,788 | 2026-12-07 — Initial commit: Murshid university regulations assistant | `docs/cleanup_report_2026-09-29.md`, `eval/eval_answers.py` |
| `data/eval/results/answers_probe.md` | 3,367 | 2026-12-07 — Initial commit: Murshid university regulations assistant | `docs/cleanup_report_2026-09-29.md`, `eval/eval_answers.py` |
| `data/eval/results/answers_prompt_clean_part1.jsonl` | 70,292 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/answers_prompt_clean_part1.md` | 61,750 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/answers_prompt_clean_part1_grades.json` | 4,920 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/answers_rest.jsonl` | 112,835 | 2026-12-07 — Initial commit: Murshid university regulations assistant | `docs/cleanup_report_2026-09-29.md` |
| `data/eval/results/answers_rest.md` | 99,654 | 2026-12-07 — Initial commit: Murshid university regulations assistant | `docs/cleanup_report_2026-09-29.md` |
| `data/eval/results/answers_subset_1.jsonl` | 17,618 | 2026-12-07 — Initial commit: Murshid university regulations assistant | `docs/cleanup_report_2026-09-29.md` |
| `data/eval/results/answers_subset_1.md` | 15,559 | 2026-12-07 — Initial commit: Murshid university regulations assistant | `docs/cleanup_report_2026-09-29.md` |
| `data/eval/results/answers_subset_2.jsonl` | 7,224 | 2026-12-07 — Initial commit: Murshid university regulations assistant | `docs/cleanup_report_2026-09-29.md` |
| `data/eval/results/answers_subset_2.md` | 6,169 | 2026-12-07 — Initial commit: Murshid university regulations assistant | `docs/cleanup_report_2026-09-29.md` |
| `data/eval/results/baseline_norerank.json` | 75,293 | 2026-12-07 — Initial commit: Murshid university regulations assistant | `eval/eval_retrieval.py` |
| `data/eval/results/baseline_norerank.md` | 1,227 | 2026-12-07 — Initial commit: Murshid university regulations assistant | `eval/eval_retrieval.py` |
| `data/eval/results/baseline_rerank.json` | 75,291 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/baseline_rerank.md` | 1,010 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/c25_other.json` | 113,951 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/c25_other.md` | 2,064 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/c30_all.json` | 218,457 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/c30_all.md` | 2,106 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/calendar_table_rerank.json` | 100,317 | 2026-12-07 — Initial commit: Murshid university regulations assistant | `docs/calendar_table_2026-09-30.md` |
| `data/eval/results/calendar_table_rerank.md` | 1,016 | 2026-12-07 — Initial commit: Murshid university regulations assistant | `docs/calendar_table_2026-09-30.md` |
| `data/eval/results/chunking_v2_rerank.json` | 99,713 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/chunking_v2_rerank.md` | 1,011 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/clean_main_rerank.json` | 82,803 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/clean_main_rerank.md` | 875 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/codeagent66_on_ours.jsonl` | 130,663 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/codeagent66_on_ours.md` | 116,187 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/colleges20_old492_rerank.json` | 23,119 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/colleges20_old492_rerank.md` | 1,027 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/colleges20_rerank.json` | 23,191 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/colleges20_rerank.md` | 654 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/exec_titles_rerank.json` | 100,348 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/exec_titles_rerank.md` | 1,013 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/final_main_norerank.json` | 90,618 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/final_main_norerank.md` | 1,164 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/final_main_rerank.json` | 90,495 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/final_main_rerank.md` | 1,085 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/final_mixed50_rerank.json` | 44,074 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/final_mixed50_rerank.md` | 574 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/fresh50_final_rerank.json` | 54,356 | 2026-12-07 — Initial commit: Murshid university regulations assistant | `docs/fresh50_test_2026-09-29.md` |
| `data/eval/results/fresh50_final_rerank.md` | 1,246 | 2026-12-07 — Initial commit: Murshid university regulations assistant | `docs/fresh50_test_2026-09-29.md` |
| `data/eval/results/fresh50_rerank.json` | 50,521 | 2026-12-07 — Initial commit: Murshid university regulations assistant | `docs/fresh50_test_2026-09-29.md` |
| `data/eval/results/fresh50_rerank.md` | 1,382 | 2026-12-07 — Initial commit: Murshid university regulations assistant | `docs/fresh50_test_2026-09-29.md` |
| `data/eval/results/grad27_retrieval.json` | 23,271 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/grad27_retrieval.md` | 872 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/grad_main_rerank.json` | 83,415 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/grad_main_rerank.md` | 970 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/history_smoke.json` | 3,769 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/prompt_clean3_run1.jsonl` | 5,302 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/prompt_clean3_run1.md` | 4,867 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/prompt_clean3_run2.jsonl` | 6,182 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/prompt_clean3_run2.md` | 5,746 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/prompt_clean_t05_run1.jsonl` | 1,016 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/prompt_clean_t05_run1.md` | 937 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/prompt_clean_t05_run2.jsonl` | 1,018 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/prompt_clean_t05_run2.md` | 939 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/prompt_clean_t10_run1.jsonl` | 1,145 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/prompt_clean_t10_run1.md` | 1,053 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/prompt_clean_t10_run2.jsonl` | 1,857 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/prompt_clean_t10_run2.md` | 1,765 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/prompt_clean_t10_run3.jsonl` | 2,108 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/prompt_clean_t10_run3.md` | 2,014 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/prompt_clean_t10b_run1.jsonl` | 1,177 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/prompt_clean_t10b_run1.md` | 1,086 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/prompt_clean_t10b_run2.jsonl` | 1,183 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/prompt_clean_t10b_run2.md` | 1,092 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/prompt_clean_t10b_run3.jsonl` | 1,155 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/prompt_clean_t10b_run3.md` | 1,062 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/prompt_final_n08_m06.jsonl` | 3,857 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/prompt_final_n08_m06.md` | 3,630 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/prompt_fix3_run1.jsonl` | 4,722 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/prompt_fix3_run1.md` | 4,287 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/prompt_fix3_run2.jsonl` | 4,808 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/prompt_fix3_run2.md` | 4,373 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/prompt_fix3_run3.jsonl` | 4,765 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/prompt_fix3_run3.md` | 4,330 | 2026-12-07 — Initial commit: Murshid university regulations assistant | لا شيء |
| `data/eval/results/scenario50_grades_2026-12-10.json` | 4,929 | 2026-12-10 — Improve KSU retrieval and answers, add scenario50 evaluation | لا شيء |
| `data/eval/results/scenario50_grades_2026-12-10_r2.json` | 5,258 | 2026-12-10 — Improve KSU retrieval and answers, add scenario50 evaluation | لا شيء |
| `data/eval/results/scenario50_grades_2026-12-10_r3.json` | 4,453 | 2026-12-10 — Improve KSU retrieval and answers, add scenario50 evaluation | لا شيء |
| `data/eval/results/scenario50_grades_2026-12-10_r4.json` | 4,629 | 2026-12-10 — Improve KSU retrieval and answers, add scenario50 evaluation | لا شيء |
| `data/eval/results/scenario50_grades_2026-12-10_r5.json` | 5,048 | 2026-12-10 — Improve KSU retrieval and answers, add scenario50 evaluation | لا شيء |
| `data/eval/results/scenario50_qa.xlsx` | 26,451 | 2026-12-10 — Improve KSU retrieval and answers, add scenario50 evaluation | لا شيء |
| `data/eval/results/scenario50_report.xlsx` | 41,919 | 2026-12-10 — Improve KSU retrieval and answers, add scenario50 evaluation | لا شيء |
| `data/eval/results/scenario50_results.jsonl` | 172,798 | 2026-12-10 — Improve KSU retrieval and answers, add scenario50 evaluation | لا شيء |
| `data/eval/results/scenario50_results_2026-12-10.jsonl` | 203,663 | 2026-12-10 — Improve KSU retrieval and answers, add scenario50 evaluation | لا شيء |
| `data/eval/results/scenario50_results_2026-12-10_r2.jsonl` | 215,703 | 2026-12-10 — Improve KSU retrieval and answers, add scenario50 evaluation | لا شيء |
| `data/eval/results/scenario50_results_2026-12-10_r3.jsonl` | 264,093 | 2026-12-10 — Improve KSU retrieval and answers, add scenario50 evaluation | لا شيء |
| `data/eval/results/scenario50_results_2026-12-10_r4.jsonl` | 264,125 | 2026-12-10 — Improve KSU retrieval and answers, add scenario50 evaluation | لا شيء |
| `data/eval/results/scenario50_results_2026-12-10_r5.jsonl` | 267,642 | 2026-12-10 — Improve KSU retrieval and answers, add scenario50 evaluation | لا شيء |

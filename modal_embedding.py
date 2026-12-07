"""خدمة bge-m3 على Modal: تحسب متجه السؤال وأوزان كلماته على GPU بدل السيرفر.

السيرفر (retrieve.py) يرسل نص السؤال ويستلم المتجه والأوزان، فلا يحتاج torch ولا النموذج
في ذاكرته. الحساب هنا هو نفسه في embedding.py (نفس النموذج ومراجعته ونفس رأس الأوزان)،
فالنتائج تطابق الفهرس المبني محلياً.

ملفات النموذج تُنزَّل وقت بناء الصورة، فتشغيل الحاوية لا ينتظر التنزيل. الحاوية تنطفئ بعد
MODAL_SCALEDOWN_SECONDS بلا طلبات، وأول سؤال بعدها ينتظر تشغيلها (قرابة نصف دقيقة).

التشغيل:
    modal deploy modal_embedding.py          نشر الخدمة (مرة، وبعد كل تعديل هنا)
    modal run modal_embedding.py             تجربة سريعة: يحسب متجه جملة ويطبع أبعاده
ثم شغّل السيرفر بـ RAG_EMBEDDING_BACKEND=modal
"""

import modal

import config

PACKAGES = [
    "numpy==2.4.6",
    "torch==2.5.1",
    "sentence-transformers==6.1.0",
    "transformers==5.17.0",
    "tokenizers==0.23.2",
    "safetensors==0.8.0",
    "huggingface_hub==1.32.0",
]


def download_model() -> None:
    """يُشغَّل مرة وقت بناء الصورة: ملفات bge-m3 ورأس الأوزان تصبح داخلها."""
    from embedding import load_embedding_model, load_sparse_head

    model = load_embedding_model(device="cpu", local_only=False)
    load_sparse_head(model[0].auto_model.config.hidden_size, local_only=False)


image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(*PACKAGES)
    .add_local_python_source("config", "embedding", copy=True)
    .run_function(download_model)
)
app = modal.App(config.MODAL_APP_NAME, image=image)


@app.cls(
    gpu=config.MODAL_GPU,
    scaledown_window=config.MODAL_SCALEDOWN_SECONDS,
    timeout=config.MODAL_TIMEOUT,
)
class Embedder:
    @modal.enter()
    def load(self) -> None:
        from embedding import load_embedding_model, load_sparse_head

        self.model = load_embedding_model(device="cuda")
        self.head = load_sparse_head(self.model[0].auto_model.config.hidden_size)

    @modal.method()
    def embed(self, texts: list[str]) -> dict:
        """متجه كل نص (مطبَّع، كما في retrieve.py) وأوزان كلماته، بترتيب النصوص."""
        from embedding import sparse_weights

        vectors = self.model.encode(
            texts,
            batch_size=config.QUERY_BATCH_SIZE,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return {
            "dense": vectors.tolist(),
            "sparse": sparse_weights(self.model, self.head, texts),
        }


@app.local_entrypoint()
def main() -> None:
    result = Embedder().embed.remote(["كم عدد الإنذارات التي تؤدي للفصل؟"])
    print(f"متجه بطول {len(result['dense'][0])}، و{len(result['sparse'][0])} كلمة لها وزن")

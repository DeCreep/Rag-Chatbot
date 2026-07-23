import logging
import time
from openai import OpenAI
from embedder import Embedder
from config import (
    GAPGPT_API_KEY,
    GAPGPT_BASE_URL,
    LLM_MODEL,
    MAX_TOKENS,
    TOP_K_RESULTS,
)

logger = logging.getLogger(__name__)


class RAGChatbot:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.client = OpenAI(
            base_url=GAPGPT_BASE_URL,
            api_key=GAPGPT_API_KEY,
            timeout=60.0,
        )

    def _build_context(self, chunks) -> str:
        parts = []
        for i, chunk in enumerate(chunks, 1):
            parts.append(
                f"[منبع {i}]\n"
                f"عنوان صفحه: {chunk.page_title}\n"
                f"آدرس: {chunk.page_url}\n"
                f"محتوا:\n{chunk.text}"
            )
        return "\n\n---\n\n".join(parts)

    def _build_prompt(self, question: str, context: str) -> str:
        return f"""تو یک دستیار هوشمند هستی که بر اساس محتوای وب‌سایت به سوالات پاسخ می‌دهی.

اطلاعات زیر از وب‌سایت استخراج شده است:

{context}

---

سوال کاربر: {question}

قوانین سخت‌گیرانه:
- تمام اطلاعات موجود در منابع بالا را با دقت بخوان
- حتی اگر اطلاعات در پرانتز، جمله فرعی، یا بین اطلاعات دیگر باشد، آن را استخراج کن
- اگر عدد یا قیمتی در هر جای متن منابع وجود دارد، دقیقاً همان را ذکر کن
- هرگز نگو اطلاعاتی وجود ندارد مگر اینکه واقعاً در هیچ جای متن نباشد
- هیچ عددی را محاسبه یا استنتاج نکن، فقط آنچه نوشته شده را بگو
- پاسخ را به زبان فارسی و کامل بده"""

    def answer(self, question: str, chat_history: list = None) -> dict:
        """
        سوال را دریافت کرده و پاسخ + منابع را برمی‌گرداند.

        Args:
            question: سوال کاربر
            chat_history: تاریخچه مکالمه برای درک سوالات پیوسته

        Returns:
            dict: {"answer": str, "sources": list[dict]}
        """
        primary_chunks = self.embedder.search(question, top_k=TOP_K_RESULTS)

        extra_chunks = []
        if chat_history and len(chat_history) >= 2:
            last_exchange = chat_history[-2:]
            history_text = "\n".join(
                [f"{m['role']}: {m['content'][:200]}" for m in last_exchange]
            )
            enriched_query = f"{history_text}\nسوال جدید: {question}"
            extra_chunks = self.embedder.search(enriched_query, top_k=5)

        seen_ids = set()
        relevant_chunks = []
        for chunk in primary_chunks + extra_chunks:
            if chunk.chunk_id not in seen_ids:
                seen_ids.add(chunk.chunk_id)
                relevant_chunks.append(chunk)

        if not relevant_chunks:
            return {
                "answer": "متاسفانه اطلاعاتی درباره این موضوع در وب‌سایت پیدا نکردم.",
                "sources": [],
            }

        context = self._build_context(relevant_chunks)
        prompt = self._build_prompt(question, context)

        max_retries = 3
        answer_text = None

        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=LLM_MODEL,
                    max_tokens=MAX_TOKENS,
                    messages=[{"role": "user", "content": prompt}],
                    timeout=60,
                )
                answer_text = response.choices[0].message.content
                break

            except Exception as e:
                logger.warning(
                    "تلاش %d از %d ناموفق: %s",
                    attempt + 1, max_retries, e
                )
                if attempt < max_retries - 1:
                    time.sleep(5)

        if answer_text is None:
            return {
                "answer": "⚠️ سرور در دسترس نیست. لطفاً دوباره امتحان کنید.",
                "sources": [],
            }

        seen_urls = set()
        sources = []
        for chunk in relevant_chunks:
            if chunk.page_url not in seen_urls:
                seen_urls.add(chunk.page_url)
                sources.append({
                    "title": chunk.page_title,
                    "url": chunk.page_url,
                })

        return {"answer": answer_text, "sources": sources}
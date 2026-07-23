# debug_chunks.py
import os
import sys
import pickle

# اضافه کردن مسیر پروژه
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from embedder import Embedder
from config import VECTOR_STORE_PATH

print("=" * 60)
print("DEBUG: بررسی chunks و جستجو")
print("=" * 60)

# بررسی وجود فایل‌ها
index_path = os.path.join(VECTOR_STORE_PATH, "index.faiss")
chunks_path = os.path.join(VECTOR_STORE_PATH, "chunks.pkl")

print(f"\n📁 بررسی فایل‌ها:")
print(f"  index.faiss: {'✅ موجود' if os.path.exists(index_path) else '❌ موجود نیست'}")
print(f"  chunks.pkl:  {'✅ موجود' if os.path.exists(chunks_path) else '❌ موجود نیست'}")

if not os.path.exists(index_path) or not os.path.exists(chunks_path):
    print("\n❌ فایل‌های لازم موجود نیستند. ابتدا crawler را اجرا کنید.")
    sys.exit(1)

# بارگذاری مستقیم chunks.pkl برای تست
print(f"\n📦 بارگذاری مستقیم chunks.pkl:")
with open(chunks_path, 'rb') as f:
    raw_chunks = pickle.load(f)
print(f"  تعداد chunks در فایل: {len(raw_chunks)}")

# بررسی وجود سارمکو در chunks
print(f"\n🔍 جستجوی دستی در chunks برای 'سارمکو':")
found = []
for chunk in raw_chunks:
    text = chunk.text if hasattr(chunk, 'text') else str(chunk)
    if any(kw in text for kw in ['سارمکو', 'سوئیس', 'swiss', 'Sarmco', '6.500', '6,500']):
        found.append(chunk)

print(f"  تعداد chunks حاوی کلمات مرتبط: {len(found)}")
for i, chunk in enumerate(found[:5]):
    print(f"\n  --- Chunk {i+1} ---")
    print(f"  URL: {getattr(chunk, 'page_url', 'N/A')}")
    print(f"  Title: {getattr(chunk, 'page_title', 'N/A')}")
    print(f"  Metadata: {getattr(chunk, 'metadata', {})}")
    print(f"  Text: {chunk.text[:300]}")

# بارگذاری Embedder
print(f"\n🤖 بارگذاری Embedder:")
embedder = Embedder.load()
print(f"  embedder.chunks تعداد: {len(embedder.chunks)}")

if len(embedder.chunks) == 0:
    print("  ⚠️ embedder.chunks خالی است، مستقیم از raw_chunks استفاده می‌کنیم")
    embedder.chunks = raw_chunks

print(f"\n⚙️ ساخت index...")
embedder.build_index()  # ✅

print(f"  ✅ Index ساخته شد")

queries = [
    "قیمت کامپوزیت سارمکو سوئیس",
    "هزینه کامپوزیت دندان سارمکو",
    "کامپوزیت سوئیس چند تومان",
    "قیمت کامپوزیت دندان تهران",
]

print(f"\n{'='*60}")
print("نتایج جستجو:")
print('='*60)

for query in queries:
    print(f"\n🔎 Query: {query}")
    print("-" * 40)
    results = embedder.search(query, top_k=10)
    if not results:
        print("  ❌ هیچ نتیجه‌ای یافت نشد")
        continue
    for i, chunk in enumerate(results):
        score = getattr(chunk, 'score', 'N/A')
        title = getattr(chunk, 'page_title', 'N/A')
        meta = getattr(chunk, 'metadata', {})
        text_preview = chunk.text[:150].replace('\n', ' ')
        print(f"  [{i+1}] score={score} | {title}")
        print(f"       meta={meta}")
        print(f"       text={text_preview}")

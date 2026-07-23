from embedder import Embedder

embedder = Embedder.load()

print(f"تعداد کل chunk: {len(embedder.chunks)}")
print(f"میانگین اندازه: {sum(len(c.text) for c in embedder.chunks) // len(embedder.chunks)}")

results = embedder.search("پرفوراسیون دندان", top_k=len(embedder.chunks))

for i, chunk in enumerate(results, 1):
    if "پرفوراسیون" in chunk.text:
        print(f"\n✅ رتبه {i} از {len(embedder.chunks)}")
        print(f"صفحه: {chunk.page_title}")
        break
else:
    print("\n❌ کلمه پرفوراسیون در هیچ chunk ای نیست!")
    print("یعنی MAX_CONTENT_LENGTH هنوز کوتاه است یا crawl نشده")
import pickle

with open("vector_store/chunks.pkl", "rb") as f:
    chunks = pickle.load(f)

sizes = [len(c.text) for c in chunks]
print(f"تعداد chunk: {len(chunks)}")
print(f"میانگین اندازه: {sum(sizes)//len(sizes)} کاراکتر")
print(f"بزرگترین chunk: {max(sizes)} کاراکتر")
print(f"کوچکترین chunk: {min(sizes)} کاراکتر")
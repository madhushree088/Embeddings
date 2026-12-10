from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

sentence = "I love Python"
embedding = model.encode(sentence)

print("Number of values:", len(embedding))

from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

sentences = [
    "I enjoy studying artificial intelligence.",
    "Machine learning is an interesting subject."
]

embeddings = model.encode(sentences)

print("Embedding shape:", embeddings.shape)
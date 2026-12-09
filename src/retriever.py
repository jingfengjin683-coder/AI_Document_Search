from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from src.chunking import chunk_text
import numpy as np

class DocumentRetriever:
    def __init__(self, documents, chunk_size=100, overlap=20):
        self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        self.chunks = []
        for doc_id, document in enumerate(documents):
            for chunk_id, chunk in enumerate(chunk_text (document, chunk_size, overlap)):
                self.chunks.append({"doc_id": doc_id, "chunk_id": chunk_id, "text": chunk})
            self.embeddings = self.model.encode_document([item["text"] for item in self.chunks]) if self.chunks else None

    def search(self, query, top_k=3):
        if self.embeddings is None:
            return[]
        query_embedding = self.model.encode_query([query])
        scores = cosine_similarity(query_embedding, self.embeddings)[0]
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [{**self.chunks[int(i)], "score": float(scores[i])} for i in top_indices]
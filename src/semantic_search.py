from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from data.documents import documents
import numpy as np

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

document_embeddings = model.encode_document(documents)

def semantic_search(query, top_k = 3):
    query_embeddings = model.encode_query([query])
    similarities = cosine_similarity(query_embeddings, document_embeddings)[0]
    sorted_indices = np.argsort(similarities)[::-1]
    top_indices = sorted_indices[:top_k]
    results =[]
    for i in top_indices:
        results.append({"id": int(i), "text": documents[i], "score": float(similarities[i])})
    return results

if __name__ == "__main__":
    query = input("Enter your search query: ")
    results = semantic_search(query, top_k=3)
    
    for result in results:
        print(f"Document ID: {result['id']}")
        print(f"Document: {result['text']}")
        print(f"Similarity: {result['score']:.4f}")
        print()
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from data.documents import documents
import numpy as np

vectoriser = TfidfVectorizer()
document_vectors = vectoriser.fit_transform(documents)
def search(query, top_k=3):
    query_vectors = vectoriser.transform([query])
    similarities = cosine_similarity(query_vectors, document_vectors)[0]
    sorted_indices = np.argsort(similarities)[::-1]
    top_indices = sorted_indices[:top_k]
    results = []
    for i in top_indices:
        results.append({"id": int(i), "text": documents[i], "score": float(similarities[i])})
    return results

if __name__ == "__main__":
    query = input("Enter your search query: ")
    results = search(query, top_k=3)
    for result in results:
        print(f"Document ID: {result['id']}")
        print(f"Document: {result['text']}")
        print(f"Similarity: {result['score']:.4f}")
        print()
from src.retriever import DocumentRetriever
from data.documents import documents

retriever = DocumentRetriever(documents, chunk_size=20, overlap=5)
results = retriever.search("How do neural networks learn?", top_k=3)
for result in results:
    print(result)
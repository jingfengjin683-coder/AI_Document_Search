from data.documents import documents
from src.retriever import DocumentRetriever
from src.llm import generate_answer


def build_prompt(question, retrieved_chunks):
    context = "\n\n".join(f"[Source{i + 1}] {item['text']}" for i, item in enumerate(retrieved_chunks))
    return f"""
You are a document question-answering assistant.

Rules:
1. Answer using only the provided context.
2. If the context does not contain enough information,
   say: "I don't have enough information to answer."
3. Cite sources using the exact format [Source 1].
4. Do not invent facts, names, dates, or citations.
5. Keep the answer concise.

Context:
{context}

Question:
{question}

Answer:
""".strip()

def answer_question(question, retriever, top_k=3):
    chunks = retriever.search(question, top_k=top_k)
    if not chunks:
        return "No relevant documents are available.", []
    prompt = build_prompt(question, chunks)
    answer = generate_answer(prompt)
    return answer, chunks

if __name__ == "__main__":
    retriever = DocumentRetriever(documents)
    question = input("Ask a question: ")
    answer, sources = answer_question(question, retriever)
    print("\nAnswer:")
    print(answer)
    print("\nRetrieved sources:")
    for i, source in enumerate(sources, start=1):
        print(f"[Source {i}] {source['text']}")

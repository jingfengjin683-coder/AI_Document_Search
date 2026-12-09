def chunk_text(text, chunk_size=100, overlap=20):
    if chunk_size <=0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid overlap")
    words = text.split()
    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        chunk_words = words[start:start + chunk_size]
        chunk = " ".join(chunk_words)
        chunks.append(chunk)
        if start + chunk_size >= len(words):
            break
    return chunks

if __name__ == "__main__":
    text = (
        "Machine learning enables computers to learn from data "
        "and make predictions based on patterns."
    )

    chunks = chunk_text(text, chunk_size=5, overlap=2)

    for i, chunk in enumerate(chunks, start=1):
        print(f"Chunk {i}: {chunk}")
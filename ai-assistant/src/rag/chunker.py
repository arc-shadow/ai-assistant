from config import CHUNK_SIZE, CHUNK_OVERLAP


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Split text into overlapping chunks by word count.

    Strategy: word-level chunking with overlap preserves sentence context
    across chunk boundaries. chunk_size=500 words fits most policy paragraphs
    without truncation. overlap=50 words ensures adjacent chunks share enough
    context that a retrieved chunk is never answer-less due to a hard cut.
    """
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end == len(words):
            break
        start += chunk_size - overlap
    return chunks


def chunk_documents(documents: list[dict]) -> list[dict]:
    """Convert loaded documents into a flat list of chunk dicts."""
    chunks = []
    for doc in documents:
        doc_chunks = chunk_text(doc["content"])
        for idx, chunk_text_content in enumerate(doc_chunks):
            chunks.append({
                "source": doc["source"],
                "title": doc["title"],
                "chunk_index": idx,
                "total_chunks": len(doc_chunks),
                "content": chunk_text_content,
            })
    return chunks

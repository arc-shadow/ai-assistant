from config import TOP_K, CONFIDENCE_THRESHOLD
from src.rag.embedder import VectorStore
from src.rag.loader import load_documents
from src.rag.chunker import chunk_documents
from pathlib import Path


class Retriever:
    def __init__(self):
        self.store = VectorStore()

    def ensure_indexed(self, docs_dir: Path, force: bool = False, progress_callback=None) -> dict:
        if self.store.is_indexed() and not force:
            return self.store.get_stats()
        documents = load_documents(docs_dir)
        if not documents:
            raise FileNotFoundError(f"No .txt documents found in {docs_dir}")
        chunks = chunk_documents(documents)
        count = self.store.index_chunks(chunks, progress_callback=progress_callback)
        return {"indexed": count, **self.store.get_stats()}

    def retrieve(self, query: str, top_k: int = TOP_K) -> list[dict]:
        return self.store.search(query, top_k=top_k)

    def retrieve_with_confidence(self, query: str, top_k: int = TOP_K) -> tuple[list[dict], float, bool]:
        """
        Returns (chunks, confidence_score, is_answerable).
        confidence_score = mean cosine similarity of top-k results.
        is_answerable = True when confidence >= CONFIDENCE_THRESHOLD.
        """
        chunks = self.retrieve(query, top_k=top_k)
        if not chunks:
            return [], 0.0, False
        confidence = float(sum(c["score"] for c in chunks) / len(chunks))
        is_answerable = confidence >= CONFIDENCE_THRESHOLD
        return chunks, confidence, is_answerable

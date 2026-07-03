import sqlite3
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from config import VECTOR_DB_PATH, EMBEDDING_MODEL


class VectorStore:
    """SQLite-backed vector store using cosine similarity."""

    def __init__(self, db_path: str = VECTOR_DB_PATH):
        self.db_path = db_path
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS embeddings (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    source      TEXT NOT NULL,
                    title       TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content     TEXT NOT NULL,
                    embedding   TEXT NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_source ON embeddings(source)")
            conn.commit()

    def is_indexed(self) -> bool:
        with sqlite3.connect(self.db_path) as conn:
            return conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0] > 0

    def index_chunks(self, chunks: list[dict], progress_callback=None) -> int:
        texts = [c["content"] for c in chunks]
        embeddings = self.model.encode(
            texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True
        )
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM embeddings")
            for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
                conn.execute(
                    "INSERT INTO embeddings (source, title, chunk_index, content, embedding) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (chunk["source"], chunk["title"], chunk["chunk_index"],
                     chunk["content"], json.dumps(emb.tolist())),
                )
                if progress_callback:
                    progress_callback(i + 1, len(texts))
            conn.commit()
        return len(texts)

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        query_emb = self.model.encode([query], normalize_embeddings=True)[0]
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT source, title, chunk_index, content, embedding FROM embeddings"
            ).fetchall()
        if not rows:
            return []
        sources, titles, idxs, contents, emb_jsons = zip(*rows)
        scores = np.array([json.loads(e) for e in emb_jsons], dtype=np.float32) @ query_emb
        ranked = sorted(zip(scores, sources, titles, idxs, contents), key=lambda x: x[0], reverse=True)
        return [
            {"score": float(s), "source": src, "title": title,
             "chunk_index": idx, "content": content}
            for s, src, title, idx, content in ranked[:top_k]
        ]

    def get_stats(self) -> dict:
        with sqlite3.connect(self.db_path) as conn:
            total = conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
            sources = conn.execute(
                "SELECT source, COUNT(*) FROM embeddings GROUP BY source"
            ).fetchall()
        return {"total_chunks": total, "documents": dict(sources)}

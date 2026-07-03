import sqlite3
from datetime import datetime
from config import FEEDBACK_DB_PATH


class FeedbackStore:
    """
    Stores user feedback (helpful / not helpful) in SQLite.

    This is NOT Reinforcement Learning from Human Feedback (RLHF).
    In RLHF the feedback signal is used to train a reward model which in turn
    fine-tunes the LLM via policy gradient methods (e.g. PPO).
    Here, feedback is logged passively for offline analysis — the underlying
    model weights are never updated. This is a passive observability mechanism,
    closer to a user satisfaction survey than RL.

    How feedback COULD be used later (without becoming RLHF):
      1. Filter low-rated Q&A pairs for human review and document improvement
      2. Track which document topics generate the most negative feedback
      3. Identify questions that are frequently asked but poorly answered
         (indicating gaps in the knowledge base)
      4. A/B test chunking or retrieval strategies and compare satisfaction rates
    """

    def __init__(self, db_path: str = FEEDBACK_DB_PATH):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS feedback (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp   TEXT NOT NULL,
                    query       TEXT NOT NULL,
                    answer      TEXT NOT NULL,
                    intent      TEXT,
                    rating      TEXT NOT NULL,
                    confidence  REAL,
                    sources     TEXT
                )
            """)
            conn.commit()

    def record(
        self,
        query: str,
        answer: str,
        rating: str,
        intent: str = "",
        confidence: float = 0.0,
        sources: list[str] = None,
    ) -> int:
        """Record feedback. rating must be 'helpful' or 'not_helpful'."""
        if rating not in ("helpful", "not_helpful"):
            raise ValueError("rating must be 'helpful' or 'not_helpful'")
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "INSERT INTO feedback (timestamp, query, answer, intent, rating, confidence, sources) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    datetime.utcnow().isoformat(),
                    query,
                    answer[:500],
                    intent,
                    rating,
                    confidence,
                    ", ".join(sources or []),
                ),
            )
            conn.commit()
            return cursor.lastrowid

    def get_summary(self) -> dict:
        with sqlite3.connect(self.db_path) as conn:
            total = conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
            helpful = conn.execute(
                "SELECT COUNT(*) FROM feedback WHERE rating='helpful'"
            ).fetchone()[0]
            recent = conn.execute(
                "SELECT timestamp, query, rating FROM feedback ORDER BY id DESC LIMIT 10"
            ).fetchall()
        return {
            "total": total,
            "helpful": helpful,
            "not_helpful": total - helpful,
            "satisfaction_rate": round(helpful / total * 100, 1) if total > 0 else 0,
            "recent": [{"timestamp": r[0], "query": r[1][:60], "rating": r[2]} for r in recent],
        }

    def get_all(self) -> list[dict]:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT id, timestamp, query, answer, intent, rating, confidence, sources "
                "FROM feedback ORDER BY id DESC"
            ).fetchall()
        return [
            {
                "id": r[0], "timestamp": r[1], "query": r[2], "answer": r[3],
                "intent": r[4], "rating": r[5], "confidence": r[6], "sources": r[7],
            }
            for r in rows
        ]

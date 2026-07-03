import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
DB_DIR = BASE_DIR / "db"
DB_DIR.mkdir(exist_ok=True)

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

VECTOR_DB_PATH = str(DB_DIR / "vectors.db")
FEEDBACK_DB_PATH = str(DB_DIR / "feedback.db")

DOCS_DIR = DATA_DIR / "documents"
CSV_DIR = DATA_DIR / "csv"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 3
CONFIDENCE_THRESHOLD = 0.30

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

from pathlib import Path


def load_documents(docs_dir: Path) -> list[dict]:
    """Load all .txt files from the documents directory."""
    documents = []
    for file_path in sorted(docs_dir.glob("*.txt")):
        text = file_path.read_text(encoding="utf-8")
        documents.append({
            "source": file_path.name,
            "title": file_path.stem.replace("_", " ").title(),
            "content": text,
            "path": str(file_path),
        })
    return documents

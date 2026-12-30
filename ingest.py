import os
from pathlib import Path
import chromadb
from dotenv import load_dotenv
from google import genai

load_dotenv()

DOCS_DIR = Path("docs")
DB_DIR = "chroma_db"
COLLECTION_NAME = "my_docs"


def chunk_text(text: str, chunk_size: int = 400, overlap: int = 60) -> list[str]:
    """Slice big text into overlapping index cards so sentences don't get lost."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        start += max(1, chunk_size - overlap)
    return chunks


def main() -> None:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY in .env")

    client = genai.Client(api_key=api_key)
    chroma = chromadb.PersistentClient(path=DB_DIR)

    # Start fresh so re-running doesn't duplicate cards
    try:
        chroma.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = chroma.create_collection(name=COLLECTION_NAME)

    ids, documents, embeddings, metadatas = [], [], [], []
    files = list(DOCS_DIR.rglob("*.txt")) + list(DOCS_DIR.rglob("*.md"))

    for file_path in files:
        raw = file_path.read_text(encoding="utf-8", errors="ignore")
        for idx, chunk in enumerate(chunk_text(raw)):
            resp = client.models.embed_content(
                model="gemini-embedding-001",
                contents=chunk,
            )
            vector = resp.embeddings[0].values

            ids.append(f"{file_path.name}-{idx}")
            documents.append(chunk)
            embeddings.append(vector)
            metadatas.append({"source": str(file_path)})

    if not documents:
        print("No .txt or .md files found in docs/. Add some and run again.")
        return

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    print(f"Packed {len(documents)} cards from {len(files)} file(s) into {DB_DIR}/.")


if __name__ == "__main__":
    main()
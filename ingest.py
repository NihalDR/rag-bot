import os
from pathlib import Path
import chromadb
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader

load_dotenv()

DOCS_DIR = Path("docs")
DB_DIR = "chroma_db"
COLLECTION_NAME = "my_docs"


def chunk_text(text: str, chunk_size: int = 400, overlap: int = 60) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        piece = text[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        start += max(1, chunk_size - overlap)
    return chunks


def extract_segments(file_path: Path) -> list[tuple[str, str]]:
    """Returns a list of (source_label, text) pairs."""
    if file_path.suffix.lower() == ".pdf":
        reader = PdfReader(str(file_path))
        segments = []
        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                segments.append((f"{file_path} (page {page_num})", text))
        return segments

    raw = file_path.read_text(encoding="utf-8", errors="ignore").strip()
    return [(str(file_path), raw)] if raw else []


def main() -> None:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY in .env")

    client = genai.Client(api_key=api_key)
    chroma = chromadb.PersistentClient(path=DB_DIR)

    try:
        chroma.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = chroma.create_collection(name=COLLECTION_NAME)

    ids, documents, embeddings, metadatas = [], [], [], []
    files = (
        list(DOCS_DIR.rglob("*.txt"))
        + list(DOCS_DIR.rglob("*.md"))
        + list(DOCS_DIR.rglob("*.pdf"))
    )

    for file_path in files:
        for source_label, text in extract_segments(file_path):
            for idx, chunk in enumerate(chunk_text(text)):
                resp = client.models.embed_content(
                    model="gemini-embedding-001",
                    contents=chunk,
                )
                ids.append(f"{source_label}-{idx}")
                documents.append(chunk)
                embeddings.append(resp.embeddings[0].values)
                metadatas.append({"source": source_label})

    if not documents:
        print("No .txt, .md, or .pdf files found in docs/.")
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
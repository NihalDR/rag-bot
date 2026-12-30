import os
from pathlib import Path
import chromadb
import streamlit as st
from dotenv import load_dotenv
from google import genai

load_dotenv()

DOCS_DIR = Path("docs")
DB_DIR = "chroma_db"
COLLECTION_NAME = "my_docs"


def get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        st.error("Missing GEMINI_API_KEY in .env")
        st.stop()
    return genai.Client(api_key=api_key)


def chunk_text(text: str, chunk_size: int = 400, overlap: int = 60) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        piece = text[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        start += max(1, chunk_size - overlap)
    return chunks


def run_ingest(client: genai.Client) -> tuple[int, int]:
    chroma = chromadb.PersistentClient(path=DB_DIR)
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
            ids.append(f"{file_path.as_posix()}-{idx}")
            documents.append(chunk)
            embeddings.append(resp.embeddings[0].values)
            metadatas.append({"source": str(file_path)})

    if documents:
        collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
    return len(documents), len(files)


def ask_rag(client: genai.Client, question: str) -> tuple[str, list[str]]:
    chroma = chromadb.PersistentClient(path=DB_DIR)
    collection = chroma.get_collection(name=COLLECTION_NAME)

    q_embed = client.models.embed_content(
        model="gemini-embedding-001",
        contents=question,
    ).embeddings[0].values

    results = collection.query(query_embeddings=[q_embed], n_results=3)
    cards = results["documents"][0] if results["documents"] else []
    sources = results["metadatas"][0] if results["metadatas"] else []

    context = "\n\n---\n\n".join(
        f"[{meta.get('source', 'doc')}]\n{card}"
        for card, meta in zip(cards, sources)
    )

    prompt = f"""You are a helpful assistant. Answer the user's question using ONLY the context below.
If the answer is not in the context, say "I don't see that in your documents."

Context:
{context}

Question: {question}
"""
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )
    used = sorted({m.get("source", "") for m in sources if m.get("source")})
    return response.text.strip(), used


# --- UI ---
st.set_page_config(page_title="RAG Document Chatbot", page_icon="📚")
st.title("📚 Document RAG Chatbot")
st.caption("Ask questions grounded strictly in your local `docs/` files.")

client = get_client()

with st.sidebar:
    st.header("Documents")
    files = list(DOCS_DIR.rglob("*.txt")) + list(DOCS_DIR.rglob("*.md"))
    if files:
        for f in files:
            st.text(f"• {f.as_posix()}")
    else:
        st.info("No .txt or .md files found in docs/.")

    if st.button("Re-ingest documents", use_container_width=True):
        with st.spinner("Packing index cards into chroma_db/..."):
            cards_count, files_count = run_ingest(client)
        st.success(f"Packed {cards_count} cards from {files_count} file(s).")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            st.caption("Sources: " + ", ".join(msg["sources"]))

if question := st.chat_input("Ask something about your documents..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching your documents..."):
            answer, used_sources = ask_rag(client, question)
        st.markdown(answer)
        if used_sources:
            st.caption("Sources: " + ", ".join(used_sources))

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": used_sources}
    )
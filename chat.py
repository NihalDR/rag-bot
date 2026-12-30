import os
import chromadb
from dotenv import load_dotenv
from google import genai

load_dotenv()

DB_DIR = "chroma_db"
COLLECTION_NAME = "my_docs"


def ask(question: str) -> None:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY in .env")

    client = genai.Client(api_key=api_key)
    chroma = chromadb.PersistentClient(path=DB_DIR)
    collection = chroma.get_collection(name=COLLECTION_NAME)

    # 1. Turn the question into coordinates
    q_embed = client.models.embed_content(
        model="gemini-embedding-001",
        contents=question,
    ).embeddings[0].values

    # 2. Fetch the 3 closest index cards
    results = collection.query(query_embeddings=[q_embed], n_results=3)
    cards = results["documents"][0] if results["documents"] else []
    sources = results["metadatas"][0] if results["metadatas"] else []

    context = "\n\n---\n\n".join(
        f"[{meta.get('source', 'doc')}]\n{card}"
        for card, meta in zip(cards, sources)
    )

    # 3. Ask Gemini using ONLY those cards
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
    print("\nAnswer:", response.text.strip())
    used = sorted({m.get("source", "") for m in sources if m.get("source")})
    if used:
        print("Sources:", ", ".join(used))


def main() -> None:
    print("RAG bot ready! Type 'exit' to quit.")
    while True:
        q = input("\nYou: ").strip()
        if not q or q.lower() in {"exit", "quit"}:
            break
        ask(q)


if __name__ == "__main__":
    main()
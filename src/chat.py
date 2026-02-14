from __future__ import annotations
import os
from dotenv import load_dotenv
import chromadb
from openai import OpenAI

load_dotenv()

EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4.1-mini")
CHROMA_PATH = os.getenv("CHROMA_PATH", ".chroma")
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "local_docs")

client = OpenAI()


def embed_query(text: str):
    res = client.embeddings.create(model=EMBED_MODEL, input=[text])
    return res.data[0].embedding


def build_context(docs, metas, max_chunks=5):
    ctx_parts = []
    for i, (d, m) in enumerate(zip(docs[:max_chunks], metas[:max_chunks]), 1):
        ctx_parts.append(f"[{i}] path={m.get('path')} chunk={m.get('chunk')}\n{d}")
    return "\n\n".join(ctx_parts)


def build_sources(metas, max_chunks=5):
    lines = []
    for i, m in enumerate(metas[:max_chunks], 1):
        path = m.get("path", "unknown")
        chunk = m.get("chunk", "unknown")
        lines.append(f"[{i}] {path} (chunk {chunk})")
    return "\n".join(lines)


def answer(question: str):
    chroma = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = chroma.get_or_create_collection(name=CHROMA_COLLECTION)

    q_emb = embed_query(question)
    res = collection.query(query_embeddings=[q_emb], n_results=5)

    docs = res["documents"][0]
    metas = res["metadatas"][0]

    if not docs:
        return "Ik kon geen relevante bronnen vinden in de index."

    context = build_context(docs, metas)
    prompt = f"""Use only the context below to answer.
If missing, say you don't know.
Cite sources as [1], [2], etc.

Question:
{question}

Context:
{context}
"""

    out = client.responses.create(
        model=CHAT_MODEL,
        input=prompt,
    )
    sources = build_sources(metas)
    return f"{out.output_text}\n\nSources:\n{sources}"


def main():
    print("RAG chat ready. Type 'exit' to quit.")
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in {"exit", "quit"}:
            break
        print("\nAssistant:\n" + answer(q))


if __name__ == "__main__":
    main()

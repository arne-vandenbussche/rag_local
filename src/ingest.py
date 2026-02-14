# Script to index local text files into a ChromaDB collection using OpenAI embeddings.
# - Recursively scans directories provided via --dir for *.md, *.txt, *.pdf, and *.docx files.
# - Chunks file contents, generates embeddings, and upserts into a persistent Chroma collection.
# - Enables semantic search/RAG over local documentation.
# Usage:
#   python this_script.py --dir <path> [--dir <path> ...]
# Configuration via environment (.env supported):
#   EMBED_MODEL         OpenAI embedding model (default: text-embedding-3-small)
#   CHROMA_PATH         Path to Chroma persistence directory (default: .chroma)
#   CHROMA_COLLECTION   Chroma collection name (default: local_docs)
# Notes:
#   - Requires OpenAI credentials in environment (e.g., OPENAI_API_KEY).
#   - Performs a simple refresh by deleting existing chunk IDs before upserting.
#   - Uses batching and tqdm progress bars.
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
from typing import List, Dict

import chromadb
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm
import os

load_dotenv()

EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
CHROMA_PATH = os.getenv("CHROMA_PATH", ".chroma")
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "local_docs")

client = OpenAI()


def iter_text_files(roots: List[Path]):
    for root in roots:
        for pattern in ("*.md", "*.txt", "*.pdf", "*.docx"):
            for p in root.rglob(pattern):
                if p.is_file():
                    yield p


def extract_text(path: Path) -> str:
    suffix = path.suffix.lower()

    if suffix in {".md", ".txt"}:
        return path.read_text(encoding="utf-8", errors="ignore")

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("Missing dependency for PDF: install 'pypdf'.") from exc
        reader = PdfReader(str(path))
        pages = []
        for page in reader.pages:
            pages.append(page.extract_text() or "")
        return "\n\n".join(pages)

    if suffix == ".docx":
        try:
            from docx import Document
        except ImportError as exc:
            raise RuntimeError("Missing dependency for DOCX: install 'python-docx'.") from exc
        doc = Document(str(path))
        return "\n".join(paragraph.text for paragraph in doc.paragraphs)

    return ""


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> List[str]:
    text = text.replace("\r\n", "\n")
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        chunks.append(text[start:end])
        if end == n:
            break
        start = end - overlap
    return chunks


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def embed_texts(texts: List[str]) -> List[List[float]]:
    res = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [d.embedding for d in res.data]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", action="append", required=True, help="Directory to index (repeatable)")
    args = parser.parse_args()

    roots = [Path(d).expanduser().resolve() for d in args.dir]

    chroma = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = chroma.get_or_create_collection(name=CHROMA_COLLECTION)

    all_docs: List[str] = []
    all_ids: List[str] = []
    all_meta: List[Dict] = []

    for md in tqdm(list(iter_text_files(roots)), desc="Reading files"):
        text = extract_text(md)
        if not text.strip():
            continue
        chunks = chunk_text(text)
        fh = file_hash(md)
        for i, ch in enumerate(chunks):
            cid = f"{md}:{fh}:{i}"
            all_ids.append(cid)
            all_docs.append(ch)
            all_meta.append({"path": str(md), "chunk": i, "file_hash": fh})

    if not all_docs:
        print("No supported files found (md, txt, pdf, docx) or no extractable text.")
        return

    # simple full refresh for v1
    try:
        collection.delete(ids=all_ids)
    except Exception:
        pass

    batch = 100
    for i in tqdm(range(0, len(all_docs), batch), desc="Embedding + indexing"):
        docs = all_docs[i:i + batch]
        ids = all_ids[i:i + batch]
        metas = all_meta[i:i + batch]
        embeds = embed_texts(docs)
        collection.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embeds)

    print(f"Indexed {len(all_docs)} chunks into '{CHROMA_COLLECTION}' at {CHROMA_PATH}")


if __name__ == "__main__":
    main()

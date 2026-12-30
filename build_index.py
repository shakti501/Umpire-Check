"""Offline indexing step for Umpire Check.

Run this once (or whenever cricket_laws.pdf changes) to parse the PDF,
build overlapping chunks, generate all-MiniLM-L6-v2 embeddings, and save
cricket.index + chunks.json alongside this script.

Usage:
    python build_index.py
"""

from pathlib import Path
import json
import faiss
import numpy as np
import pymupdf
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "cricket_laws.pdf"
INDEX_PATH = BASE_DIR / "cricket.index"
CHUNKS_PATH = BASE_DIR / "chunks.json"

RUNNING_HEADER = "Laws of Cricket 2017 Code (3rd Edition - 2022)"
CHUNK_SIZE = 700
OVERLAP = 150
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def load_pages(pdf_path: Path) -> list[str]:
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"Could not find {pdf_path.name} in {pdf_path.parent}. "
            "Place cricket_laws.pdf in the same folder as build_index.py."
        )

    pages: list[str] = []
    with pymupdf.open(str(pdf_path)) as doc:
        for page in doc:
            text = page.get_text("text")
            text = text.replace(RUNNING_HEADER, "")
            pages.append(text.strip())
    return pages


def chunk_pages_text(
    pages: list[str], chunk_size: int = CHUNK_SIZE, overlap: int = OVERLAP
) -> tuple[list[str], list[int]]:
    chunks: list[str] = []
    chunk_pages: list[int] = []

    for page_num, page_text in enumerate(pages, start=1):
        start = 0
        while start < len(page_text):
            end = start + chunk_size
            chunk = page_text[start:end].strip()

            if chunk:
                chunks.append(chunk)
                chunk_pages.append(page_num)

            if end >= len(page_text):
                break
            start += chunk_size - overlap

    return chunks, chunk_pages


def main() -> None:
    print(f"Loading PDF: {PDF_PATH.name}")
    pages = load_pages(PDF_PATH)
    print(f"Pages loaded: {len(pages)}")

    chunks, chunk_pages = chunk_pages_text(pages)
    print(f"Chunks created: {len(chunks)} (size={CHUNK_SIZE}, overlap={OVERLAP})")

    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)

    print("Encoding chunks...")
    embeddings = model.encode(
        chunks,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    embeddings = np.asarray(embeddings, dtype="float32")

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, str(INDEX_PATH))

    payload = {
        "source_pdf": PDF_PATH.name,
        "embedding_model": EMBEDDING_MODEL,
        "chunk_size": CHUNK_SIZE,
        "overlap": OVERLAP,
        "chunks": chunks,
        "chunk_pages": chunk_pages,
    }
    CHUNKS_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Saved FAISS index : {INDEX_PATH} ({index.ntotal} vectors, {embeddings.shape[1]}D)")
    print(f"Saved chunk store : {CHUNKS_PATH}")


if __name__ == "__main__":
    main()

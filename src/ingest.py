"""
Ingestion pipeline: Parse PDFs, extract text + tables, chunk, embed, and store in ChromaDB.

Usage:
    python -m src.ingest                  # Ingest all documents
    python -m src.ingest --max-docs 10    # Ingest first 10 only
"""

import re
from datetime import datetime, timezone
from pathlib import Path

import chromadb
import fitz  # PyMuPDF — high-speed local PDF parser
from sentence_transformers import SentenceTransformer

from src.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    DATA_DIR,
    DOMAIN_PATTERNS,
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_MODEL,
    SECTION_KEYWORDS,
    VECTOR_DB_DIR,
)

# ── Lazy-loaded embedding model (cached after first call) ──────────────────────
_embed_model: SentenceTransformer | None = None


def get_embed_model() -> SentenceTransformer:
    """Load the sentence-transformers model once and cache it globally."""
    global _embed_model
    if _embed_model is None:
        print(f"Loading embedding model '{EMBEDDING_MODEL}'...")
        _embed_model = SentenceTransformer(EMBEDDING_MODEL)
    return _embed_model


# ── Domain & Section Classification ───────────────────────────────────────────

def classify_domain(filename: str) -> str:
    """Classify a PDF's domain by matching its filename against known regex patterns."""
    for domain, patterns in DOMAIN_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, filename, re.IGNORECASE):
                return domain
    return "unknown"


def detect_section(text: str) -> str:
    """Guess which section a chunk belongs to by checking its opening text for keywords."""
    lower = text[:200].lower().strip()
    for section, keywords in SECTION_KEYWORDS.items():
        for kw in keywords:
            if lower.startswith(kw) or f"\n{kw}" in lower:
                return section
    return "unknown"


# ── PDF Metadata Extraction ───────────────────────────────────────────────────

def extract_doc_title(doc: fitz.Document, first_page_text: str) -> str:
    """Extract document title from PDF metadata, falling back to the first non-empty line."""
    metadata_title = doc.metadata.get("title", "").strip()
    if metadata_title and len(metadata_title) > 3:
        return metadata_title

    lines = [line.strip() for line in first_page_text.split("\n") if line.strip()]
    if lines:
        candidate = lines[0][:200]
        if len(candidate) > 5:
            return candidate
    return "Untitled"


# ── Table Extraction ──────────────────────────────────────────────────────────

def table_to_markdown(table) -> str:
    """Convert a PyMuPDF table object to a markdown-formatted string."""
    rows = table.extract()
    if not rows:
        return ""

    header = rows[0]
    col_count = len(header)

    lines = ["| " + " | ".join(str(c) if c else "" for c in header) + " |"]
    lines.append("| " + " | ".join(["---"] * col_count) + " |")

    for row in rows[1:]:
        # Pad rows that have fewer columns than the header
        cells = list(row) + [""] * (col_count - len(row))
        lines.append("| " + " | ".join(str(c) if c else "" for c in cells[:col_count]) + " |")

    return "\n".join(lines)


# ── Text Chunking ─────────────────────────────────────────────────────────────

def recursive_char_split(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into overlapping chunks, preferring natural break points.

    Tries to split on paragraph breaks first, then newlines, then sentences,
    then spaces — preserving readability while staying within chunk_size.
    """
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    separators = ["\n\n", "\n", ". ", " "]
    chunks: list[str] = []
    start = 0

    while start < len(text):
        end = start + chunk_size

        if end >= len(text):
            chunk = text[start:]
            if chunk.strip():
                chunks.append(chunk)
            break

        # Find the best split point in the second half of the window
        split_pos = None
        for sep in separators:
            search_start = start + chunk_size // 2
            idx = text.rfind(sep, search_start, end)
            if idx != -1:
                split_pos = idx + len(sep)
                break

        if split_pos is None:
            split_pos = end

        chunk = text[start:split_pos]
        if chunk.strip():
            chunks.append(chunk)

        # Step back by `overlap` chars to provide context continuity
        start = split_pos - overlap

    return chunks


# ── Chunk-level Heuristic Detectors ───────────────────────────────────────────

def has_high_digit_ratio(text: str, threshold: float = 0.15) -> bool:
    """True if >15% of characters are digits (likely numeric/tabular content)."""
    if not text:
        return False
    return sum(c.isdigit() for c in text) / len(text) > threshold


def has_citation_markers(text: str) -> bool:
    """True if text contains academic citation patterns like [1] or 'et al.'."""
    return bool(re.search(r"\[\d+\]|et al\.", text))


def has_figure_reference(text: str) -> bool:
    """True if text references a figure (e.g., 'Figure 1', 'Fig. 2')."""
    return bool(re.search(r"(?:Figure|Fig\.?)\s*\d+", text, re.IGNORECASE))


def has_table_markers(text: str) -> bool:
    """True if text contains table-like patterns (e.g., 'Table 1' or pipe-delimited rows)."""
    return bool(re.search(r"Table\s+\d+|(\|.*\|)", text, re.IGNORECASE))


def is_header_heavy(text: str) -> bool:
    """True if >40% of lines are short uppercase text (likely a title/header page)."""
    lines = [line for line in text.split("\n") if line.strip()]
    if len(lines) < 2:
        return False
    short_upper = sum(1 for line in lines if len(line.strip()) < 60 and line.strip().isupper())
    return short_upper / len(lines) > 0.4


# ── Embedding ─────────────────────────────────────────────────────────────────

def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a list of texts using the local sentence-transformers model."""
    model = get_embed_model()
    embeddings = model.encode(texts, show_progress_bar=False)
    return embeddings.tolist()


# ── Document Discovery ────────────────────────────────────────────────────────

def discover_documents() -> list[dict]:
    """Walk data/{id}/ directories and return a list of PDF info dicts."""
    docs = []
    for entry in sorted(DATA_DIR.iterdir(), key=lambda e: int(e.name) if e.name.isdigit() else 0):
        if not entry.is_dir() or not entry.name.isdigit():
            continue
        pdfs = list(entry.glob("*.pdf"))
        if not pdfs:
            continue
        pdf_path = pdfs[0]
        docs.append({
            "doc_id": entry.name,
            "pdf_path": pdf_path,
            "filename": pdf_path.name,
            "file_size_bytes": pdf_path.stat().st_size,
        })
    return docs


# ── Per-Document Processing ───────────────────────────────────────────────────

def _build_metadata(
    *, filename, page_num, chunk_index, doc_id, total_pages, domain,
    file_size, doc_title, chunk_text, content_type, table_index,
    rel_position, is_first, is_last, timestamp,
) -> dict:
    """Assemble the 20+ metadata fields attached to every chunk in ChromaDB."""
    return {
        # Core attribution
        "source_filename": filename,
        "page_number": page_num,
        "chunk_index": chunk_index,
        "doc_id": doc_id,
        # Document-level
        "total_pages": total_pages,
        "domain": domain,
        "file_size_bytes": file_size,
        "doc_title": doc_title,
        # Chunk-level
        "chunk_length": len(chunk_text),
        "word_count": len(chunk_text.split()),
        "content_type": content_type,
        "table_index": table_index,
        "has_numeric_data": has_high_digit_ratio(chunk_text),
        "has_references": has_citation_markers(chunk_text) if content_type == "text" else False,
        "contains_figure_ref": has_figure_reference(chunk_text) if content_type == "text" else False,
        "contains_table_markers": has_table_markers(chunk_text) if content_type == "text" else True,
        "is_header_heavy": is_header_heavy(chunk_text) if content_type == "text" else False,
        # Positional
        "relative_position": round(rel_position, 3),
        "is_first_page": is_first,
        "is_last_page": is_last,
        "section_hint": detect_section(chunk_text) if content_type == "text" else "unknown",
        # Retrieval utility
        "embedding_model": EMBEDDING_MODEL,
        "ingestion_timestamp": timestamp,
    }


def process_document(doc_info: dict) -> list[dict]:
    """Parse a single PDF and return a list of chunk dicts (text + metadata)."""
    doc_id = doc_info["doc_id"]
    pdf_path = doc_info["pdf_path"]
    filename = doc_info["filename"]
    file_size = doc_info["file_size_bytes"]
    domain = classify_domain(filename)
    timestamp = datetime.now(timezone.utc).isoformat()

    try:
        doc = fitz.open(str(pdf_path))
    except Exception as e:
        print(f"  [ERROR] Cannot open {filename}: {e}")
        return []

    total_pages = len(doc)
    first_page_text = doc[0].get_text() if total_pages > 0 else ""
    doc_title = extract_doc_title(doc, first_page_text)

    chunks: list[dict] = []
    shared = dict(
        filename=filename, doc_id=doc_id, total_pages=total_pages,
        domain=domain, file_size=file_size, doc_title=doc_title, timestamp=timestamp,
    )

    for page_idx in range(total_pages):
        page = doc[page_idx]
        page_num = page_idx + 1
        page_text = page.get_text()
        is_first = page_idx == 0
        is_last = page_idx == total_pages - 1
        rel_position = page_idx / max(total_pages - 1, 1)

        page_shared = dict(**shared, page_num=page_num, rel_position=rel_position,
                           is_first=is_first, is_last=is_last)

        # ── Text chunks ──
        text_chunks = recursive_char_split(page_text, CHUNK_SIZE, CHUNK_OVERLAP)
        for c_idx, chunk_text in enumerate(text_chunks):
            chunks.append({
                "id": f"{doc_id}_p{page_num}_c{c_idx}",
                "text": chunk_text,
                "metadata": _build_metadata(
                    **page_shared, chunk_index=c_idx, chunk_text=chunk_text,
                    content_type="text", table_index=-1,
                ),
            })

        # ── Table chunks (preserved whole, not split) ──
        try:
            tables = page.find_tables()
            for t_idx, table in enumerate(tables):
                md_table = table_to_markdown(table)
                if not md_table.strip():
                    continue
                chunks.append({
                    "id": f"{doc_id}_p{page_num}_t{t_idx}",
                    "text": md_table,
                    "metadata": _build_metadata(
                        **page_shared, chunk_index=len(text_chunks) + t_idx,
                        chunk_text=md_table, content_type="table", table_index=t_idx,
                    ),
                })
        except Exception:
            pass

    doc.close()
    return chunks


# ── Main Ingestion Loop ───────────────────────────────────────────────────────

def run_ingestion(max_docs: int | None = None):
    """Parse all PDFs, embed chunks, and store in ChromaDB."""
    VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(VECTOR_DB_DIR))

    # Fresh start: drop existing collection to avoid stale/duplicate data
    existing = [c.name for c in client.list_collections()]
    if COLLECTION_NAME in existing:
        print(f"Deleting existing collection '{COLLECTION_NAME}'...")
        client.delete_collection(COLLECTION_NAME)

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    documents = discover_documents()
    if max_docs:
        documents = documents[:max_docs]
    print(f"Found {len(documents)} documents to ingest.\n")

    total_chunks = 0
    for doc_idx, doc_info in enumerate(documents):
        print(f"[{doc_idx + 1}/{len(documents)}] Processing: {doc_info['filename']} (doc_id={doc_info['doc_id']})")

        chunks = process_document(doc_info)
        if not chunks:
            print("  -> No chunks extracted, skipping.\n")
            continue

        texts = [c["text"] for c in chunks]
        print(f"  -> {len(chunks)} chunks extracted. Embedding...")

        embeddings = embed_texts(texts)

        # Store in ChromaDB in batches
        ids = [c["id"] for c in chunks]
        metadatas = [c["metadata"] for c in chunks]
        for i in range(0, len(ids), EMBEDDING_BATCH_SIZE):
            collection.add(
                ids=ids[i : i + EMBEDDING_BATCH_SIZE],
                documents=texts[i : i + EMBEDDING_BATCH_SIZE],
                embeddings=embeddings[i : i + EMBEDDING_BATCH_SIZE],
                metadatas=metadatas[i : i + EMBEDDING_BATCH_SIZE],
            )

        total_chunks += len(chunks)
        print(f"  -> Stored {len(chunks)} chunks. Running total: {total_chunks}\n")

    print("=" * 60)
    print(f"Ingestion complete. {total_chunks} chunks from {len(documents)} documents.")
    print(f"ChromaDB stored at: {VECTOR_DB_DIR}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ingest PDFs into ChromaDB")
    parser.add_argument("--max-docs", type=int, default=None, help="Limit to first N documents")
    args = parser.parse_args()

    run_ingestion(max_docs=args.max_docs)

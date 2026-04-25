"""
Centralized configuration for the MCP RAG server.
All model names, paths, chunking params, and domain classification rules live here.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
VECTOR_DB_DIR = BASE_DIR / "vector_db"

# ── API Keys ───────────────────────────────────────────────────────────────────
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
COHERE_API_KEY = os.getenv("COHERE_API_KEY", "")

# ── Models ─────────────────────────────────────────────────────────────────────
# Local embedding model (sentence-transformers) — no API key needed, no rate limits
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

# Gemini for routing (answerable/unanswerable) and grounded answer generation
ROUTER_MODEL = "gemini-2.5-flash"
GENERATION_MODEL = "gemini-2.5-flash"

# Cohere for cross-encoder reranking (free tier: 1000 calls/month)
RERANK_MODEL = "rerank-v3.5"

# ── ChromaDB ───────────────────────────────────────────────────────────────────
COLLECTION_NAME = "nexla_documents"

# ── Chunking ───────────────────────────────────────────────────────────────────
CHUNK_SIZE = 1000       # Characters per text chunk
CHUNK_OVERLAP = 100     # Overlap between consecutive chunks for context continuity
EMBEDDING_BATCH_SIZE = 100

# ── Retrieval Pipeline ─────────────────────────────────────────────────────────
INITIAL_RETRIEVAL_K = 15  # Broad recall: fetch top-15 from vector search
RERANK_TOP_N = 5          # Precision: Cohere narrows to top-5 with source diversity

# ── Domain Classification ──────────────────────────────────────────────────────
# Regex patterns matched against PDF filenames to infer document domain.
# This avoids running an expensive classifier — filename patterns are >95% accurate.
DOMAIN_PATTERNS = {
    "nlp": [
        r"^P\d{2}-\d+\.pdf$",            # ACL anthology: P19-1598.pdf
        r"^N\d{2}-\d+\.pdf$",            # NAACL: N18-1187.pdf
        r"^D\d{2}-\d+\.pdf$",            # EMNLP: D19-1539.pdf
        r"^S\d{2}-\d+\.pdf$",            # SemEval
        r"^\d{4}\.(acl|emnlp|naacl|coling|eacl)",  # 2020.acl-main.207.pdf
    ],
    "financial": [
        r"^(NYSE|NASDAQ)_",              # NYSE_BAC_2020.pdf
        r"annual.report",
        r"holdings.*\d{4}",              # roche-holdings_2021.pdf
    ],
    "government": [
        r"^DoS-",                        # DoS-Geospatial-Data-Strategy.pdf
        r"^Country_Reports",
        r"^FY-\d{4}",                    # FY-2021-Agency-Financial-Report.pdf
        r"Agency.*Financial.*Report",
        r"Geospatial",
    ],
    "news": [
        r"^\d{8}\.pdf$",                 # 20231013.pdf (date-based filenames)
    ],
    "legal": [
        r"^USCOURTS-",                   # USCOURTS-laed-2_16-md-02740-84.pdf
    ],
    "patent": [
        r"^\d{7,10}\.pdf$",             # 2023555900.pdf (numeric-ID filings)
    ],
}

# ── Section Detection ──────────────────────────────────────────────────────────
# Keywords matched against the first 200 chars of a chunk to guess its section.
SECTION_KEYWORDS = {
    "abstract": ["abstract"],
    "introduction": ["introduction", "1. introduction", "1 introduction"],
    "methodology": ["method", "methodology", "approach", "model", "framework"],
    "results": ["results", "experiments", "evaluation", "findings"],
    "conclusion": ["conclusion", "summary", "future work"],
    "references": ["references", "bibliography"],
}

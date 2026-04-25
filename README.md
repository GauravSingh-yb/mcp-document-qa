# Nexla MCP Document Q&A Server

A **two-stage Retrieval-Augmented Generation (RAG)** server built on the **Model Context Protocol (MCP)**. It ingests 229 PDF documents across five domains and exposes a `query_documents` tool that any MCP-compatible AI agent can call to get grounded, cited answers.

---

## Table of Contents

1. [Setup Instructions](#setup-instructions)
2. [Architecture Overview](#architecture-overview)
3. [Tool Documentation](#tool-documentation)
4. [Example Interaction Log](#example-interaction-log)
5. [Design Choices](#design-choices)
6. [Known Limitations & Future Work](#known-limitations--future-work)
7. [Vibe Coding Reflection](#vibe-coding-reflection)
8. [Project Structure](#project-structure)

---

## 1. Setup Instructions

### Prerequisites

- **Python 3.10+**
- Two free API keys:
  - **Google AI** (for routing + generation): https://aistudio.google.com/apikey
  - **Cohere** (for reranking): https://dashboard.cohere.com/api-keys

### Step 1: Configure API Keys

```bash
cp .env.example .env
```

Edit `.env` and paste your keys:

```
GOOGLE_API_KEY=your-google-api-key-here
COHERE_API_KEY=your-cohere-api-key-here
```

### Step 2: Install Dependencies

```bash
make setup
```

### Step 3: Ingest Documents

```bash
make ingest                                    # All 229 documents (~15-20 min)
.venv/bin/python -m src.ingest --max-docs 10   # Or just first 10 for quick testing
```

### Step 4: Run the MCP Server

```bash
make run
```

### Quick Test

```bash
make ask
# Prompt: "What is the primary challenge addressed by the Linked WikiText-2 dataset?"
```

### Available Commands

| Command | Purpose |
|---|---|
| `make setup` | Create venv and install dependencies |
| `make ingest` | Parse all PDFs, embed, store in ChromaDB |
| `make run` | Start the MCP server |
| `make ask` | Interactive Q&A prompt |
| `make clean` | Remove venv and vector database |

---

## 2. Architecture Overview

### Query Pipeline (5 Stages)

```
User Question
     │
     ▼
┌──────────────────────────────────────────────────────┐
│  Stage 1: Lite Router (Gemini 2.5 Flash)             │
│     → Classifies: answerable / unanswerable          │
│     → Short-circuits off-topic questions early       │
└──────────────┬───────────────────────────────────────┘
               │ answerable
               ▼
┌──────────────────────────────────────────────────────┐
│  Stage 2: Embed Query (sentence-transformers)        │
│     → Local model: all-MiniLM-L6-v2 (384-dim)       │
│     → Same model used at ingestion time              │
└──────────────┬───────────────────────────────────────┘
               ▼
┌──────────────────────────────────────────────────────┐
│  Stage 3: Vector Search (ChromaDB, top 15 chunks)    │
│     → Cosine similarity, cross-document retrieval    │
│     → Optional metadata filters (filename, domain)   │
└──────────────┬───────────────────────────────────────┘
               ▼
┌──────────────────────────────────────────────────────┐
│  Stage 4: Rerank (Cohere rerank-v3.5, top 5)         │
│     → Cross-encoder relevance scoring                │
│     → Source diversity: prioritizes chunks from      │
│       different documents for multi-doc awareness    │
└──────────────┬───────────────────────────────────────┘
               ▼
┌──────────────────────────────────────────────────────┐
│  Stage 5: Grounded Generation (Gemini 2.5 Flash)     │
│     → Strict citation: [Source: file.pdf, Page X]    │
│     → Refuses to hallucinate beyond provided context │
│     → Synthesizes across multiple source documents   │
└──────────────────────────────────────────────────────┘
```

**Why two-stage retrieval?** Vector search gives broad recall (top-15), but embedding similarity alone often ranks marginally relevant chunks too high. Cohere's cross-encoder reranker reads each chunk alongside the question and produces a much sharper relevance score, pruning to the top-5 highest-signal chunks.

**Why source diversity?** After Cohere scores all chunks, a diversity pass ensures the top-5 includes chunks from multiple documents when available. This directly addresses the multi-document awareness requirement.

### Ingestion Strategy

| Content Type | How It's Handled |
|---|---|
| **Text** | Extracted via `page.get_text()`, split with a recursive character splitter (1000 chars, 100 overlap). Splits prefer natural boundaries: `\n\n` → `\n` → `. ` → ` `. Each chunk gets a `section_hint` (abstract, methodology, results, etc.) based on keyword matching. |
| **Tables** | Detected via `page.find_tables()`, converted to markdown, and stored as single whole chunks (`content_type: "table"`) to preserve row/column structure. |
| **Images** | **Intentionally skipped.** PyMuPDF can extract image bytes but cannot interpret them. Adding a vision API per image across 229 docs would exhaust free-tier quotas. Image-dependent questions (~8% of the dataset) are gracefully declined rather than hallucinated. |

### Metadata Per Chunk (20+ fields)

- **Attribution**: `source_filename`, `page_number`, `chunk_index`, `doc_id`
- **Document-level**: `total_pages`, `domain`, `file_size_bytes`, `doc_title`
- **Content**: `content_type` (text/table), `chunk_length`, `word_count`, `has_numeric_data`
- **Positional**: `relative_position`, `is_first_page`, `is_last_page`, `section_hint`
- **Structural**: `contains_table_markers`, `contains_figure_ref`, `has_references`, `is_header_heavy`
- **Retrieval**: `embedding_model`, `ingestion_timestamp`

### Document Domains

| Domain | Count | Example Files |
|---|---|---|
| NLP/ACL Papers | ~50 | `P19-1598.pdf`, `2020.acl-main.207.pdf` |
| Financial Reports | ~35 | `NYSE_BAC_2020.pdf`, `NASDAQ_AMGN_2020.pdf` |
| Government Reports | ~45 | `DoS-Geospatial-Data-Strategy.pdf` |
| News Articles | ~50 | `20231013.pdf`, `20220715.pdf` |
| Legal Documents | ~5 | `USCOURTS-laed-2_16-md-02740-84.pdf` |
| Patents/Filings | ~44 | `2023555900.pdf`, `2021687414.pdf` |

---

## 3. Tool Documentation

The server exposes **3 MCP tools**. `query_documents` is the core Q&A tool required by the assignment. `list_documents` and `get_document_info` were added to give MCP clients (and human testers) a way to inspect what's been indexed — knowing which documents exist, how many chunks they produced, and whether tables were extracted helps debug retrieval issues and verify ingestion without needing direct database access.

### `query_documents`

The primary Q&A tool. Runs the full 5-stage pipeline (router → embed → retrieve → rerank → generate).

| Parameter | Type | Required | Description |
|---|---|---|---|
| `question` | string | Yes | The natural language question to answer |
| `document_filter` | string | No | Exact PDF filename to scope search (e.g., `"P19-1598.pdf"`) |
| `domain_filter` | string | No | One of: `nlp`, `financial`, `government`, `news`, `legal`, `patent` |

**Returns:** `answer` (with citations), `sources` (list), `router_decision`, `chunks_retrieved`, `chunks_after_rerank`

```bash
.venv/bin/python -m src.ask query "What is the top-1 accuracy of the Oracle KGLM on birthdate prediction?"
```

```
A: The top-1 accuracy of the Oracle KGLM on birthdate prediction is 65%.
   [Source: P19-1598.pdf, Page 4]

--- Pipeline: router=answerable | retrieved=15 | reranked=5 ---
  [P19-1598.pdf, Page 4] relevance=0.9512
  [P19-1598.pdf, Page 5] relevance=0.8834
  ...
```

### `list_documents`

Lists all indexed documents. No API calls required.

```bash
.venv/bin/python -m src.ask list
```

```
Total indexed documents: 229

  ID  Filename                                      Domain       Pages Chunks
--------------------------------------------------------------------------------
   0  P19-1598.pdf                                  nlp             10     53
   1  W18-4401.pdf                                  unknown         11     50
   2  P19-1164.pdf                                  nlp              6     35
   ...
```

### `get_document_info`

Detailed metadata for a single document. No API calls required.

```bash
.venv/bin/python -m src.ask info 57
```

```
Document 57: NYSE_DHR_2020.pdf
  Title:            Untitled
  Domain:           financial
  Pages:            162
  File size:        25588 KB
  Total chunks:     928
    Text chunks:    741
    Table chunks:   187
  Pages w/ tables:  34
```

---

## 4. Example Interaction Log

Below are real outputs from the system. All text other than the Q&A content was edited for readability.

### Text-based (answerable)

```
Q: What was the core revenue growth percentage including Cytiva for Danaher in 2020?
A: The core sales growth including Cytiva for Danaher in 2020 was 9.5%
   [Source: NYSE_DHR_2020.pdf, Page 59] [Source: NYSE_DHR_2020.pdf, Page 154].
```

### Table-based (answerable)

```
Q: How many documents are there in the training set of the Linked WikiText-2 Corpus?
A: There are 600 documents in the training set of the Linked WikiText-2 Corpus
   [Source: P19-1598.pdf, Page 5].
```

### Multi-document (cross-document synthesis)

```
Q: Compare these two metrics: Danaher's 2020 core revenue growth and Toyota's
   year-on-year operating income change in fiscal 2021.
A: Danaher's 2020 core sales growth (Non-GAAP) was 6.5%
   [Source: NYSE_DHR_2020.pdf, Page 154]. Toyota's operating income had a
   year-on-year change of -8.4% in fiscal 2021
   [Source: NYSE_TM_2021.pdf, Page 49].
```

### Unanswerable (correctly refused)

```
Q: What is the estimated CO2 emissions of training a GPT-5 model according to the paper?
A: I don't have enough information in the available documents to answer this question.
```

### Image-based (limitation)

```
Q: In the picture at the top of the newspaper, what are the soldiers standing on?
A: I don't have enough information in the available documents to answer this question.
```

---

## 5. Design Choices

| Decision | Rationale |
|---|---|
| **Two-stage retrieval** | Cohere reranking prunes 15 chunks to the top 5, ensuring the LLM receives only high-signal context while minimizing token costs. A source-diversity pass guarantees multi-document awareness. |
| **Local embeddings** | `sentence-transformers/all-MiniLM-L6-v2` runs locally with no API calls — eliminates rate limits and cost during ingestion of 229 documents. |
| **Cohere reranker** | Purpose-built cross-encoder model (`rerank-v3.5`) outperforms LLM-based scoring in both speed and relevance accuracy for this task. |
| **$0 API cost** | Google Gemini 2.5 Flash (free tier) for routing/generation + local embeddings + Cohere free trial = production-grade accuracy at zero cost. |
| **PyMuPDF** | High-speed local PDF parsing with structured table extraction via `find_tables()`. No cloud dependency for document processing. |

---

## 6. Known Limitations & Future Work

### Current Limitations

- **No image/figure interpretation** — PyMuPDF extracts image bytes but cannot interpret visual content. Questions requiring figure understanding (~8% of the QA dataset) are gracefully declined rather than hallucinated.
- **Imperfect table extraction** — `page.find_tables()` works well for structured tables with cell borders, but purely visually aligned text (no underlying ruling lines) may not be captured.
- **Free-tier rate limits** — Google Gemini's free tier caps daily generation requests. Heavy usage may hit `429 RESOURCE_EXHAUSTED`.
- **Embedding accuracy trade-off** — `all-MiniLM-L6-v2` (384-dim) is slightly less accurate than cloud APIs like OpenAI `text-embedding-3-small`, but eliminates all rate limits for bulk ingestion.

### Future Work

Given more time and resources, these improvements would meaningfully enhance the system:

- **Vision API integration for images** — Run a multimodal model (e.g., Gemini Vision, GPT-4o) on extracted images to generate textual descriptions, then index those descriptions as chunks. This would unlock the ~8% of questions that currently require figure interpretation.
- **Upgrade to a higher-quality embedding model** — Replace `all-MiniLM-L6-v2` with a larger model like `all-mpnet-base-v2` (768-dim) or a cloud embedding API with paid-tier quotas for better retrieval accuracy.
- **Hybrid search (dense + sparse)** — Combine vector similarity with BM25 keyword matching for better handling of exact-match queries (e.g., specific numbers, entity names, legal case IDs).
- **Incremental ingestion** — Currently, re-ingestion drops the entire collection. Supporting incremental adds/updates would allow new documents to be indexed without re-processing the full corpus.
- **Evaluation pipeline** — Build an automated accuracy benchmark against the provided QA pairs (by question type: text-only, multimodal-t, unanswerable, etc.) to measure and track retrieval + generation quality over time.
- **Caching layer** — Cache Gemini router/generation responses for repeated or similar queries to reduce API calls and latency.
- **Metadata-filtered retrieval** — Expose the rich metadata (domain, section, content type) as user-facing filters in the MCP tool, enabling queries like "search only in financial reports" or "only look at tables."
- **Confidence scoring** — Return a confidence estimate alongside the answer based on reranker relevance scores and chunk coverage, helping users gauge answer reliability.

---

## 7. Vibe Coding Reflection

### AI Tooling Setup

This project was built using **Cursor** (AI-augmented IDE) with Claude as the primary coding assistant. The development workflow followed an iterative prompt-driven approach:

1. **Scaffolding** — Cursor generated the initial FastMCP boilerplate, project structure, Makefile, and ChromaDB persistence layer.
2. **Iterative refinement** — Each pipeline stage was built and tested incrementally: ingestion → retrieval → reranking → generation.
3. **Debugging** — Cursor helped diagnose `ModuleNotFoundError` with `fastmcp run`, FastMCP v3 breaking changes, and the `google-generativeai` → `google-genai` SDK migration.

### Where AI Helped Most

- Generating the 20+ metadata heuristic functions (digit ratio, citation markers, section keywords)
- Wiring up ChromaDB persistence and handling its type constraints (no nested dicts, no `None`)
- Migrating between SDK versions when APIs changed

### Where Manual Work Was Essential

- **Metadata pipeline integrity** — Ensuring 20+ fields survived the full pipeline without silent data loss
- **Source diversity logic** — Designing and coding the reranking diversity pass for multi-document awareness
- **Table extraction edge cases** — Financial reports vs. academic papers needed different markdown conversion testing
- **Router prompt engineering** — Getting Gemini to reliably output valid JSON with fallback parsing
- **Chunking boundary tuning** — Adjusting separator priority to avoid splitting mid-table or mid-citation

### My View on AI Tooling in Software Engineering

- **Design first, prompt second.** I only turn to AI after the full design is documented and reviewed. AI is useful for suggesting ideas and trade-offs, but every suggestion gets accepted, rejected, or adapted based on the actual product requirements — not taken at face value.
- **Ownership matters more than ever.** With AI generating code at speed, it's easy to drift from the task. The developer's job shifts from writing every line to curating, validating, and ensuring the output stays aligned with the intended scope.
- **The direction is right.** AI tooling is substantially accelerating development and making junior and mid-level engineers far more independent — the gap between "knowing how to build it" and "actually building it" is shrinking fast.

---

## 8. Project Structure

```
nexla-mcp-rag-server/
├── src/
│   ├── __init__.py        # Package marker
│   ├── config.py          # All constants, model names, paths, domain patterns
│   ├── ingest.py          # PDF parsing, table extraction, chunking, embedding, ChromaDB storage
│   ├── server.py          # FastMCP server: query_documents, list_documents, get_document_info
│   └── ask.py             # CLI for querying, listing, and inspecting documents
├── data/                  # 229 subdirectories, each with a PDF + QA JSONL file
├── vector_db/             # ChromaDB persistent storage (created by `make ingest`)
├── requirements.txt       # Python dependencies
├── .env.example           # API key template (safe to commit)
├── .gitignore             # Excludes .env, .venv/, vector_db/, __pycache__/
├── Makefile               # setup, ingest, run, ask, clean
└── README.md
```

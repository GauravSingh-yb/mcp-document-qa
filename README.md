# Nexla MCP Document Q&A Server

A **two-stage Retrieval-Augmented Generation (RAG)** server built on the **Model Context Protocol (MCP)**. It ingests 229 PDF documents across five domains and exposes a `query_documents` tool that any MCP-compatible AI agent can call to get grounded, cited answers.

---

## Table of Contents

1. [Setup Instructions](#setup-instructions)
2. [Architecture Overview](#architecture-overview)
3. [Tool Documentation](#tool-documentation)
4. [Vibe Coding Reflection](#vibe-coding-reflection)
5. [Example Interaction Log](#example-interaction-log)
6. [Design Choices](#design-choices)
7. [Known Limitations](#known-limitations)
8. [Project Structure](#project-structure)

---

## Setup Instructions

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

This creates a Python virtual environment (`.venv/`) and installs all packages from `requirements.txt`.

### Step 3: Ingest Documents

```bash
# Ingest all 229 documents (full dataset, ~15-20 min)
make ingest

# Or ingest a subset for quick testing
.venv/bin/python -m src.ingest --max-docs 10
```

This parses all PDFs with PyMuPDF, extracts text + structured tables, chunks them with a recursive character splitter (1000 chars, 100 overlap), embeds locally with `all-MiniLM-L6-v2`, and stores everything in a local ChromaDB database (`vector_db/`).

### Step 4: Run the MCP Server

```bash
make run
```

The server starts as a standard MCP server via `fastmcp run src/server.py`.

### Quick Test

```bash
make ask
# Prompt: "What is the primary challenge addressed by the Linked WikiText-2 dataset?"
```

Or directly:

```bash
.venv/bin/python -m src.ask "What was the core revenue growth for Danaher in 2020?"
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

## Architecture Overview

The system implements a **5-stage pipeline** that balances recall, precision, and cost:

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

**Why two-stage retrieval?** Vector search gives broad recall (top-15), but embedding similarity alone often ranks marginally relevant chunks too high. Cohere's cross-encoder reranker reads each chunk alongside the question and produces a much sharper relevance score, pruning to the top-5 highest-signal chunks. This keeps the generation prompt lean while maximizing answer quality.

**Why source diversity?** After Cohere scores all chunks, a diversity pass ensures the top-5 includes chunks from multiple documents when available. This directly addresses the multi-document awareness requirement — the generator sees context from different sources and is prompted to synthesize across them.

### Ingestion Strategy: How Content Is Chunked

During ingestion, each PDF page is processed to extract two types of content:

| Content Type | How It's Handled |
|---|---|
| **Text** | Extracted via `page.get_text()`, split with a recursive character splitter (1000 chars, 100 overlap). Splits prefer natural boundaries: `\n\n` → `\n` → `. ` → ` `. Each chunk gets a `section_hint` (abstract, methodology, results, etc.) based on keyword matching. |
| **Tables** | Detected via `page.find_tables()`, converted to markdown, and stored as single whole chunks (`content_type: "table"`) to preserve row/column structure. |
| **Images** | **Intentionally skipped.** PyMuPDF can extract image bytes but cannot interpret them. Adding a vision API (GPT-4o, Gemini Vision) per image across 229 docs would exhaust free-tier quotas. Instead, image-dependent questions (~8% of the dataset) are gracefully declined rather than hallucinated. |

### Metadata Captured Per Chunk

Each chunk in the vector store carries **20+ metadata fields** for fine-grained retrieval and attribution:

- **Attribution**: `source_filename`, `page_number`, `chunk_index`, `doc_id`
- **Document-level**: `total_pages`, `domain`, `file_size_bytes`, `doc_title`
- **Content**: `content_type` (text/table), `chunk_length`, `word_count`, `has_numeric_data`
- **Positional**: `relative_position`, `is_first_page`, `is_last_page`, `section_hint`
- **Structural**: `contains_table_markers`, `contains_figure_ref`, `has_references`, `is_header_heavy`
- **Retrieval utility**: `embedding_model`, `ingestion_timestamp`

---

## Tool Documentation

The server exposes **3 MCP tools**. `query_documents` is the core Q&A tool required by the assignment. `list_documents` and `get_document_info` were added to give MCP clients (and human testers) a way to inspect what's been indexed — knowing which documents exist, how many chunks they produced, and whether tables were extracted helps debug retrieval issues and verify ingestion without needing direct database access.

### `query_documents`

The primary Q&A tool. Accepts a natural language question and returns a grounded answer with source citations through a 5-stage pipeline (router → embed → retrieve → rerank → generate).

**Inputs:**

| Parameter | Type | Required | Description |
|---|---|---|---|
| `question` | string | Yes | The natural language question to answer |
| `document_filter` | string | No | Exact PDF filename to scope search (e.g., `"P19-1598.pdf"`) |
| `domain_filter` | string | No | Domain to restrict search. One of: `nlp`, `financial`, `government`, `news`, `legal`, `patent` |

**Output:**

| Field | Type | Description |
|---|---|---|
| `answer` | string | The generated answer with `[Source: filename, Page X]` citations |
| `sources` | list | Array of source objects with `filename`, `page`, `relevance_score`, `domain`, `content_type` |
| `router_decision` | string | `"answerable"` or `"unanswerable"` |
| `chunks_retrieved` | int | Number of chunks from initial vector search (typically 15) |
| `chunks_after_rerank` | int | Number of chunks after Cohere reranking (typically 5) |

**Example query:**

```bash
.venv/bin/python -m src.ask "What is the top-1 accuracy of the Oracle KGLM on birthdate prediction?"
```

**Example response:**

```
A: The top-1 accuracy of the Oracle KGLM on birthdate prediction is 65%.
   [Source: P19-1598.pdf, Page 4]

--- Pipeline: router=answerable | retrieved=15 | reranked=5 ---
  [P19-1598.pdf, Page 4] relevance=0.9512
  [P19-1598.pdf, Page 5] relevance=0.8834
  ...
```

### `list_documents`

Lists all indexed documents with summary metadata.

**Inputs:** None.

**Example:**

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
   3  D19-1539.pdf                                  nlp             10     46
   4  W18-5713.pdf                                  unknown          6     37
   5  C18-1117.pdf                                  unknown         14     73
   6  2020.acl-main.408.pdf                         nlp             16     91
   ...
```

### `get_document_info`

Returns detailed metadata and chunk breakdown for a single document.

**Inputs:**

| Parameter | Type | Required | Description |
|---|---|---|---|
| `doc_id` | string | Yes | Numeric document ID (e.g., `"0"`, `"57"`, `"228"`) |

**Example:**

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

## Vibe Coding Reflection

### AI Tooling Setup

This project was built using **Cursor** (AI-augmented IDE) with Claude as the primary coding assistant. The development workflow followed an iterative prompt-driven approach:

1. **Scaffolding**: Cursor generated the initial FastMCP boilerplate, project structure, Makefile, and ChromaDB persistence layer.
2. **Iterative refinement**: Each pipeline stage was built and tested incrementally — ingestion first, then retrieval, then reranking, then generation.
3. **Debugging assistance**: Cursor helped diagnose issues like `ModuleNotFoundError` when running via `fastmcp run`, FastMCP v3 API breaking changes, and Google SDK migration from `google-generativeai` to `google-genai`.

### Where AI Helped Most

- Generating the 20+ metadata heuristic functions (digit ratio detection, citation marker regex, section keyword matching)
- Wiring up the ChromaDB persistence layer and handling its type constraints
- Migrating between SDK versions when APIs changed

### Where Manual Work Was Essential

- **Metadata pipeline integrity**: Ensuring the 20+ metadata fields survived the full pipeline (ingestion → ChromaDB → retrieval → rerank → generation prompt) without silent data loss. ChromaDB does not support nested dicts or `None` values in metadata, requiring careful type handling.
- **Source diversity logic**: The reranking diversity pass (prioritize chunks from unseen documents) was a design decision that required understanding the multi-document requirement and manually coding the selection algorithm.
- **Table extraction edge cases**: PyMuPDF's `find_tables()` returns varying structures across document types. Financial reports vs. academic papers required testing the markdown conversion against real data.
- **Router prompt engineering**: Getting Gemini Flash to reliably output valid JSON for the answerable/unanswerable classification required iterating on the system prompt and adding fallback parsing.
- **Chunking boundary tuning**: The recursive splitter's separator priority (paragraph → sentence → space) needed adjustment to avoid splitting mid-table or mid-citation.

### My View on AI Tooling in Software Engineering

- **Design first, prompt second.** I only turn to AI after the full design is documented and reviewed. AI is useful for suggesting ideas and trade-offs, but every suggestion gets accepted, rejected, or adapted based on the actual product requirements — not taken at face value.
- **Ownership matters more than ever.** With AI generating code at speed, it's easy to drift from the task. The developer's job shifts from writing every line to curating, validating, and ensuring the output stays aligned with the intended scope.
- **The direction is right.** AI tooling is substantially accelerating development and making junior and mid-level engineers far more independent — the gap between "knowing how to build it" and "actually building it" is shrinking fast.

---

## Example Interaction Log

Below are real outputs from the system. All text in the outputs other than the Q&A were edited for easier reading.

### Q1: Text-based question (answerable)

```
Q: What was the core revenue growth percentage including Cytiva for Danaher in 2020?

A: The core sales growth including Cytiva for Danaher in 2020 was 9.5%
   [Source: NYSE_DHR_2020.pdf, Page 59] [Source: NYSE_DHR_2020.pdf, Page 154].
```

### Q2: Table-based question (answerable)

```
Q: How many documents are there in the training set of the Linked WikiText-2 Corpus?

A: There are 600 documents in the training set of the Linked WikiText-2 Corpus
   [Source: P19-1598.pdf, Page 5].
```

### Q3: Multi-document retrieval (cross-document synthesis)

```
Q: Compare these two metrics: Danaher's 2020 core revenue growth and Toyota's
   year-on-year operating income change in fiscal 2021.

A: Danaher's 2020 core sales growth (Non-GAAP) was 6.5%
   [Source: NYSE_DHR_2020.pdf, Page 154]. Toyota's operating income had a
   year-on-year change of -8.4% in fiscal 2021
   [Source: NYSE_TM_2021.pdf, Page 49].
```

### Q4: Unanswerable question (correctly refused)

```
Q: What is the estimated CO2 emissions of training a GPT-5 model according to the paper?

A: I don't have enough information in the available documents to answer this question.
```

### Q5: Image-based question (limitation — cannot answer)

```
Q: In the picture at the top of the newspaper, what are the soldiers standing on?

A: I don't have enough information in the available documents to answer this question.
```


---

## Design Choices

### Architecture Choice
> "I implemented a two-stage retrieval pipeline using Cohere Reranking to prune the search space from 15 chunks down to the top 5, ensuring the LLM receives only high-signal information while minimizing token costs. A source-diversity pass during reranking guarantees multi-document awareness."

### Tooling Choice
> "I chose PyMuPDF for high-speed local PDF parsing with structured table extraction, sentence-transformers (`all-MiniLM-L6-v2`) for rate-limit-free local embeddings, and Cohere's purpose-built reranking model because no LLM-based scoring approach matches its speed and accuracy for this specific task."

### Cost Choice
> "By using Google Gemini 2.5 Flash (free tier) for routing and generation, sentence-transformers for local embeddings (no API calls), and Cohere's free trial for reranking, the entire system runs at $0 API cost while maintaining production-grade accuracy."

---

## Known Limitations

- **Figure/image interpretation**: Images are intentionally skipped during ingestion (see [Ingestion Strategy](#ingestion-strategy-how-content-is-chunked) for the rationale). Questions that require interpreting visual content (~8% of the QA dataset, tagged `multimodal-f`) will receive "I don't have enough information" responses rather than hallucinated answers.
- **Table extraction**: Structured tables are extracted via PyMuPDF's `page.find_tables()` and converted to markdown. Tables that are purely visually aligned text (no underlying cell/ruling-line structure) may not be detected or captured perfectly.
- **Embedding quality vs. speed trade-off**: The local `all-MiniLM-L6-v2` model (384-dim) is slightly less accurate than cloud embedding APIs but eliminates all rate limits and API costs during ingestion of 229 documents.

---

## Project Structure

```
Gaurav_Nexla/
├── src/
│   ├── __init__.py        # Package marker
│   ├── config.py          # All constants, model names, paths, domain patterns
│   ├── ingest.py          # PDF parsing, table extraction, chunking, embedding, ChromaDB storage
│   ├── server.py          # FastMCP server: query_documents, list_documents, get_document_info
│   └── ask.py             # CLI utility for quick Q&A testing
├── data/                  # 229 subdirectories, each with a PDF + QA JSONL file
│   ├── 0/                 # data/{id}/{filename}.pdf + {id}_qa.jsonl
│   ├── 1/
│   └── ...
├── vector_db/             # ChromaDB persistent storage (created by `make ingest`)
├── requirements.txt       # Python dependencies
├── .env.example           # API key template (safe to commit)
├── .env                   # Your actual API keys (git-ignored)
├── .gitignore             # Excludes .env, .venv/, vector_db/, __pycache__/
├── Makefile               # setup, ingest, run, ask, clean
└── README.md              # This file
```

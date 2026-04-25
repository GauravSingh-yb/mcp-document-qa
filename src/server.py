"""
MCP Server with two-stage RAG pipeline.

Pipeline: Question → Router → Embed → Vector Search (top-15) → Cohere Rerank (top-5) → Gemini Generation
Each answer includes [Source: filename, Page X] citations.

Run with: fastmcp run src/server.py
"""

import json
import sys
from pathlib import Path

# Ensure project root is importable when run via `fastmcp run src/server.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chromadb
import cohere
from google import genai
from fastmcp import FastMCP
from sentence_transformers import SentenceTransformer

from src.config import (
    COHERE_API_KEY,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    GENERATION_MODEL,
    GOOGLE_API_KEY,
    INITIAL_RETRIEVAL_K,
    RERANK_MODEL,
    RERANK_TOP_N,
    ROUTER_MODEL,
    VECTOR_DB_DIR,
)

# ── MCP Server & Client Initialization ─────────────────────────────────────────

mcp = FastMCP("Nexla Document Q&A Server")

gemini_client = genai.Client(api_key=GOOGLE_API_KEY)
co = cohere.ClientV2(api_key=COHERE_API_KEY)

# Lazy-loaded embedding model (same model used during ingestion)
_embed_model: SentenceTransformer | None = None


def _get_embed_model() -> SentenceTransformer:
    global _embed_model
    if _embed_model is None:
        _embed_model = SentenceTransformer(EMBEDDING_MODEL)
    return _embed_model


def _get_collection():
    """Open the ChromaDB collection. Raises if vector_db/ doesn't exist yet."""
    if not VECTOR_DB_DIR.exists():
        raise RuntimeError(
            "Vector database not found. Run 'make ingest' first to index the documents."
        )
    client = chromadb.PersistentClient(path=str(VECTOR_DB_DIR))
    return client.get_collection(COLLECTION_NAME)


# ── Pipeline Stage 1: Lite Router ──────────────────────────────────────────────

def _route_question(question: str) -> dict:
    """Classify whether the question is answerable from our document corpus.

    Uses Gemini Flash as a cheap gate to short-circuit clearly off-topic questions
    (e.g., cooking recipes, sports scores) before burning Cohere/embedding credits.
    """
    prompt = f"""You are a routing classifier for a document Q&A system.
The system contains documents from these domains: NLP/ACL research papers, financial annual reports (NYSE/NASDAQ filings), U.S. government/State Department reports, news articles, and legal/court documents.

Given the user's question, classify it as:
- "answerable" if it could plausibly be answered from documents in these domains
- "unanswerable" if it is clearly about a topic none of these documents would cover (e.g., cooking recipes, sports scores, personal questions)

Respond with ONLY a JSON object: {{"decision": "answerable"}} or {{"decision": "unanswerable", "reason": "brief explanation"}}

Question: {question}"""

    response = gemini_client.models.generate_content(
        model=ROUTER_MODEL,
        contents=prompt,
    )
    text = response.text.strip()

    # Gemini sometimes wraps JSON in markdown code fences
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Default to answerable if parsing fails — better to try than to refuse
        return {"decision": "answerable"}


# ── Pipeline Stage 2: Query Embedding ──────────────────────────────────────────

def _embed_query(question: str) -> list[float]:
    """Embed the question using the same local model used during ingestion."""
    model = _get_embed_model()
    return model.encode(question).tolist()


# ── Pipeline Stage 3: Vector Retrieval ─────────────────────────────────────────

def _retrieve_chunks(
    question_embedding: list[float],
    n_results: int,
    document_filter: str | None = None,
    domain_filter: str | None = None,
) -> dict:
    """Search ChromaDB for the top-N most similar chunks, with optional metadata filters."""
    collection = _get_collection()

    # Build ChromaDB `where` clause from optional filters
    where_clauses = []
    if document_filter:
        where_clauses.append({"source_filename": document_filter})
    if domain_filter:
        where_clauses.append({"domain": domain_filter})

    where = None
    if len(where_clauses) == 1:
        where = where_clauses[0]
    elif len(where_clauses) > 1:
        where = {"$and": where_clauses}

    return collection.query(
        query_embeddings=[question_embedding],
        n_results=n_results,
        where=where,
        include=["documents", "metadatas", "distances"],
    )


# ── Pipeline Stage 4: Reranking with Source Diversity ──────────────────────────

def _rerank_chunks(question: str, documents: list[str], metadatas: list[dict]) -> list[dict]:
    """Rerank chunks via Cohere, then apply source diversity to span multiple documents.

    Strategy:
      1. Cohere scores all retrieved chunks by relevance.
      2. The highest-scored chunk is always selected.
      3. For remaining slots, prefer chunks from unseen documents.
      4. Fill any leftover slots with next-best chunks regardless of source.
    """
    if not documents:
        return []

    top_n_for_rerank = min(len(documents), INITIAL_RETRIEVAL_K)
    response = co.rerank(
        model=RERANK_MODEL,
        query=question,
        documents=documents,
        top_n=top_n_for_rerank,
    )

    scored = []
    for result in response.results:
        idx = result.index
        scored.append({
            "text": documents[idx],
            "metadata": metadatas[idx],
            "relevance_score": round(result.relevance_score, 4),
        })

    if len(scored) <= RERANK_TOP_N:
        return scored

    # Diversity pass: always keep the top chunk, then prioritize unseen documents
    selected = [scored[0]]
    seen_docs = {scored[0]["metadata"].get("source_filename")}

    for chunk in scored[1:]:
        doc_name = chunk["metadata"].get("source_filename")
        if doc_name not in seen_docs:
            selected.append(chunk)
            seen_docs.add(doc_name)
            if len(selected) >= RERANK_TOP_N:
                break

    # Fill remaining slots with next-best chunks (even if same document)
    for chunk in scored[1:]:
        if chunk not in selected:
            selected.append(chunk)
            if len(selected) >= RERANK_TOP_N:
                break

    return selected


# ── Pipeline Stage 5: Grounded Generation ──────────────────────────────────────

def _generate_answer(question: str, chunks: list[dict]) -> str:
    """Send reranked chunks to Gemini with a strict grounding prompt.

    The prompt enforces: cite every sentence, refuse to hallucinate,
    and synthesize across multiple documents when relevant.
    """
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk["metadata"]
        source = meta.get("source_filename", "Unknown")
        page = meta.get("page_number", "?")
        context_parts.append(
            f"[Chunk {i} | Source: {source}, Page {page}]\n{chunk['text']}"
        )
    context = "\n\n---\n\n".join(context_parts)

    prompt = f"""You are a precise document Q&A assistant. Use ONLY the provided context to answer the question.

RULES:
1. If the answer is not in the provided context, respond: "I don't have enough information in the available documents to answer this question."
2. Every factual sentence in your answer MUST end with a citation in the format [Source: filename, Page X].
3. The context may come from MULTIPLE different documents. When this is the case, synthesize information across all sources and cite each document appropriately. Compare or combine information from different documents when relevant to the question.
4. Be concise and accurate. Do not speculate or add information beyond what the context provides.
5. When answering questions about tables or numeric data, be precise with the numbers.

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""

    response = gemini_client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt,
    )
    return response.text.strip()


# ── MCP Tools ──────────────────────────────────────────────────────────────────

@mcp.tool
def query_documents(
    question: str,
    document_filter: str | None = None,
    domain_filter: str | None = None,
) -> dict:
    """Ask a natural language question over the indexed PDF documents.

    Uses a two-stage retrieval pipeline: vector search (top-15) followed by
    Cohere reranking (top-5 with source diversity) and grounded generation
    with source citations.

    Args:
        question: The natural language question to answer.
        document_filter: Optional exact PDF filename to restrict search to (e.g. "P19-1598.pdf").
        domain_filter: Optional domain to restrict search to. One of: nlp, financial, government, news, legal, patent.

    Returns:
        A dict with the grounded answer, source citations, and pipeline metadata.
    """
    # Stage 1: Lite Router — short-circuit off-topic questions
    router_result = _route_question(question)
    if router_result.get("decision") == "unanswerable":
        return {
            "answer": f"This question appears to be outside the scope of the available documents. {router_result.get('reason', '')}",
            "sources": [],
            "router_decision": "unanswerable",
            "chunks_retrieved": 0,
            "chunks_after_rerank": 0,
        }

    # Stage 2: Embed the query
    question_embedding = _embed_query(question)

    # Stage 3: Vector retrieval (broad recall)
    results = _retrieve_chunks(
        question_embedding, INITIAL_RETRIEVAL_K, document_filter, domain_filter
    )
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    if not documents:
        return {
            "answer": "No relevant documents were found for your question.",
            "sources": [],
            "router_decision": "answerable",
            "chunks_retrieved": 0,
            "chunks_after_rerank": 0,
        }

    # Stage 4: Cohere rerank with source diversity
    reranked = _rerank_chunks(question, documents, metadatas)

    # Stage 5: Grounded generation with citations
    answer = _generate_answer(question, reranked)

    sources = [
        {
            "filename": chunk["metadata"].get("source_filename", "Unknown"),
            "page": chunk["metadata"].get("page_number", 0),
            "relevance_score": chunk["relevance_score"],
            "domain": chunk["metadata"].get("domain", "unknown"),
            "content_type": chunk["metadata"].get("content_type", "text"),
        }
        for chunk in reranked
    ]

    return {
        "answer": answer,
        "sources": sources,
        "router_decision": "answerable",
        "chunks_retrieved": len(documents),
        "chunks_after_rerank": len(reranked),
    }


@mcp.tool
def list_documents() -> dict:
    """List all indexed documents with their metadata.

    Returns:
        A dict with total document count and a list of document summaries
        including filename, domain, page count, and chunk count.
    """
    collection = _get_collection()
    total = collection.count()

    # Paginate to avoid SQLite "too many SQL variables" error on large collections
    docs: dict[str, dict] = {}
    batch_size = 5000
    for offset in range(0, total, batch_size):
        batch = collection.get(
            include=["metadatas"],
            limit=batch_size,
            offset=offset,
        )
        for meta in batch.get("metadatas", []):
            doc_id = meta.get("doc_id", "")
            if doc_id not in docs:
                docs[doc_id] = {
                    "doc_id": doc_id,
                    "filename": meta.get("source_filename", ""),
                    "domain": meta.get("domain", "unknown"),
                    "total_pages": meta.get("total_pages", 0),
                    "file_size_bytes": meta.get("file_size_bytes", 0),
                    "doc_title": meta.get("doc_title", ""),
                    "chunk_count": 0,
                }
            docs[doc_id]["chunk_count"] += 1

    doc_list = sorted(docs.values(), key=lambda d: int(d["doc_id"]))
    return {"total_documents": len(doc_list), "documents": doc_list}


@mcp.tool
def get_document_info(doc_id: str) -> dict:
    """Get detailed metadata for a specific document by its numeric ID.

    Args:
        doc_id: The numeric document ID (e.g. "0", "42", "228").

    Returns:
        Document metadata including filename, domain, page count,
        and breakdown of text vs. table chunks.
    """
    collection = _get_collection()
    results = collection.get(where={"doc_id": doc_id}, include=["metadatas"])
    metadatas = results.get("metadatas", [])

    if not metadatas:
        return {"error": f"No document found with doc_id '{doc_id}'."}

    first = metadatas[0]
    text_chunks = sum(1 for m in metadatas if m.get("content_type") == "text")
    table_chunks = sum(1 for m in metadatas if m.get("content_type") == "table")
    pages_with_tables = len({
        m.get("page_number") for m in metadatas if m.get("content_type") == "table"
    })

    return {
        "doc_id": doc_id,
        "filename": first.get("source_filename", ""),
        "doc_title": first.get("doc_title", ""),
        "domain": first.get("domain", "unknown"),
        "total_pages": first.get("total_pages", 0),
        "file_size_bytes": first.get("file_size_bytes", 0),
        "total_chunks": len(metadatas),
        "text_chunks": text_chunks,
        "table_chunks": table_chunks,
        "pages_with_tables": pages_with_tables,
    }


if __name__ == "__main__":
    mcp.run()

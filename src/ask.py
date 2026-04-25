"""
CLI to interact with all MCP tools: query, list, and document info.

Usage:
    python -m src.ask query "What is the main finding of paper P19-1598?"
    python -m src.ask list
    python -m src.ask info 0
    make ask                    # Interactive prompt (query mode)
"""

import json
import sys
from pathlib import Path

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.server import query_documents, list_documents, get_document_info

HELP = """
Usage:
  python -m src.ask query "Your question here"     Ask a question (runs full RAG pipeline)
  python -m src.ask list                           List all indexed documents
  python -m src.ask info <doc_id>                  Get detailed info for a document

Examples:
  python -m src.ask query "What was Danaher's core revenue growth in 2020?"
  python -m src.ask list
  python -m src.ask info 0
  python -m src.ask info 57
""".strip()


def handle_query(args: list[str]):
    if not args:
        print("Error: Please provide a question.")
        print('  python -m src.ask query "Your question here"')
        sys.exit(1)

    question = " ".join(args)
    print(f"Q: {question}\n")

    result = query_documents(question)

    print(f"A: {result['answer']}\n")
    print(
        f"--- Pipeline: router={result['router_decision']}"
        f" | retrieved={result['chunks_retrieved']}"
        f" | reranked={result['chunks_after_rerank']} ---"
    )
    for s in result["sources"]:
        print(f"  [{s['filename']}, Page {s['page']}] relevance={s['relevance_score']}")


def handle_list():
    result = list_documents()
    print(f"Total indexed documents: {result['total_documents']}\n")
    print(f"{'ID':>4}  {'Filename':<45} {'Domain':<12} {'Pages':>5} {'Chunks':>6}")
    print("-" * 80)
    for doc in result["documents"]:
        print(
            f"{doc['doc_id']:>4}  {doc['filename']:<45} {doc['domain']:<12} "
            f"{doc['total_pages']:>5} {doc['chunk_count']:>6}"
        )


def handle_info(args: list[str]):
    if not args:
        print("Error: Please provide a document ID.")
        print("  python -m src.ask info 0")
        sys.exit(1)

    doc_id = args[0]
    result = get_document_info(doc_id)

    if "error" in result:
        print(f"Error: {result['error']}")
        sys.exit(1)

    print(f"Document {result['doc_id']}: {result['filename']}")
    print(f"  Title:            {result['doc_title']}")
    print(f"  Domain:           {result['domain']}")
    print(f"  Pages:            {result['total_pages']}")
    print(f"  File size:        {result['file_size_bytes'] / 1024:.0f} KB")
    print(f"  Total chunks:     {result['total_chunks']}")
    print(f"    Text chunks:    {result['text_chunks']}")
    print(f"    Table chunks:   {result['table_chunks']}")
    print(f"  Pages w/ tables:  {result['pages_with_tables']}")


def main():
    if len(sys.argv) < 2:
        print(HELP)
        sys.exit(1)

    command = sys.argv[1].lower()
    args = sys.argv[2:]

    if command == "query":
        handle_query(args)
    elif command == "list":
        handle_list()
    elif command == "info":
        handle_info(args)
    else:
        # No subcommand given — treat entire input as a query for backward compatibility
        handle_query(sys.argv[1:])


if __name__ == "__main__":
    main()

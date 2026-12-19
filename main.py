"""Command-line entry point.

Usage:
    python main.py ingest
    python main.py ask "What is the total investment announced?"
"""
import argparse
import logging
import sys

from rag.exceptions import RAGError
from rag.ingestion import run_ingestion
from rag.rag_chain import RAGAssistant
from rag.retrieval import build_hybrid_retriever


def main() -> int:
    parser = argparse.ArgumentParser(description="Hybrid RAG Assistant")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest", help="Build the index from the PDF")
    ask = sub.add_parser("ask", help="Ask a question")
    ask.add_argument("question")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)
    try:
        if args.command == "ingest":
            print(f"Indexed {run_ingestion()} chunks.")
        else:
            result = RAGAssistant(build_hybrid_retriever()).ask(args.question)
            print(result["answer"])
            for doc in result["sources"]:
                print(f"  - page {doc.metadata.get('page', '?')}")
    except (RAGError, EnvironmentError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
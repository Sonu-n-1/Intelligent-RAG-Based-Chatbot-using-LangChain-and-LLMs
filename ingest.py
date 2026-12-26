#!/usr/bin/env python
"""Build the vector index from data/raw (+ data/urls.txt).

    python ingest.py                 # add everything (incremental for Chroma)
    python ingest.py --rebuild       # wipe the index and rebuild from scratch
    python ingest.py --data-dir my_docs --embedding-provider ollama
"""
import argparse
import sys
from pathlib import Path

from rag_chatbot.config import Settings
from rag_chatbot.ingestion import NoDocumentsError, ingest
from rag_chatbot.utils import setup_logging, skip_streamlit_email_prompt
from rag_chatbot.vectorstore import IndexMismatchError


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rebuild", action="store_true", help="delete the existing index first")
    ap.add_argument("--data-dir", type=Path)
    ap.add_argument("--no-urls", action="store_true", help="skip URLs listed in data/urls.txt")
    ap.add_argument("--vector-store", choices=["chroma", "faiss"])
    ap.add_argument("--embedding-provider", choices=["huggingface", "openai", "ollama", "fake"])
    ap.add_argument("--embedding-model")
    ap.add_argument("--chunk-size", type=int)
    ap.add_argument("--chunk-overlap", type=int)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    setup_logging("DEBUG" if args.verbose else "INFO")
    skip_streamlit_email_prompt()  # so `streamlit run app.py` later starts without asking for an e-mail
    settings = Settings.from_env().with_overrides(
        data_dir=args.data_dir.resolve() if args.data_dir else None,
        vector_store=args.vector_store,
        embedding_provider=args.embedding_provider,
        embedding_model=args.embedding_model,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    try:
        report = ingest(settings, rebuild=args.rebuild, include_urls=not args.no_urls)
    except (NoDocumentsError, IndexMismatchError, ValueError, RuntimeError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1

    print("\nIngestion complete")
    print(f"  documents : {report.documents}")
    print(f"  chunks    : {report.chunks}")
    print(f"  sources   : {len(report.sources)} -> {', '.join(report.sources)}")
    print(f"  index     : {report.index_dir}")
    print(f"  embeddings: {settings.embedding_provider}:{settings.resolved_embedding_model}")
    print(f"  time      : {report.seconds:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

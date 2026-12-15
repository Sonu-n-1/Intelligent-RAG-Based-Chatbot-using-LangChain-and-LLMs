"""Orchestrates steps 1-4: load -> chunk -> embed -> index."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence

from .chunking import split_documents
from .config import Settings
from .embeddings import get_embeddings
from .loaders import load_all, load_file
from .vectorstore import build_index, check_index_compatibility

logger = logging.getLogger(__name__)


class NoDocumentsError(RuntimeError):
    pass


@dataclass
class IngestReport:
    documents: int
    chunks: int
    sources: List[str] = field(default_factory=list)
    index_dir: Optional[Path] = None
    seconds: float = 0.0
    rebuilt: bool = False


def ingest(
    settings: Settings,
    rebuild: bool = False,
    paths: Optional[Sequence[Path]] = None,
    include_urls: bool = True,
) -> IngestReport:
    """Build (or extend) the vector index.

    * `paths=None`  -> ingest everything in DATA_DIR (+ URLS_FILE).
    * `paths=[...]` -> ingest only those files and add them to the existing index (Chroma).
    """
    settings.validate()
    started = time.time()

    if paths:
        docs = []
        for p in paths:
            docs.extend(load_file(Path(p), root=settings.data_dir))
    else:
        docs = load_all(settings, include_urls=include_urls)
    if not docs:
        raise NoDocumentsError(
            f"No documents found. Put PDF/MD/TXT/CSV files in {settings.data_dir} "
            f"or add URLs to {settings.urls_file}."
        )

    chunks = split_documents(docs, settings.chunk_size, settings.chunk_overlap)
    logger.info("%d documents -> %d chunks", len(docs), len(chunks))

    if not rebuild:
        check_index_compatibility(settings)
    embeddings = get_embeddings(settings)
    build_index(chunks, embeddings, settings, rebuild=rebuild)

    return IngestReport(
        documents=len(docs),
        chunks=len(chunks),
        sources=sorted({c.metadata.get("source", "?") for c in chunks}),
        index_dir=settings.index_dir,
        seconds=time.time() - started,
        rebuilt=rebuild,
    )

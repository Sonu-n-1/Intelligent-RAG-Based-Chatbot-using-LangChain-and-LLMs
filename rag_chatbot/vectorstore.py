"""Step 4 - Vector store indexing (ChromaDB or FAISS) with a reproducibility manifest."""
from __future__ import annotations

import json
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore

from .config import Settings

logger = logging.getLogger(__name__)
MANIFEST_NAME = "manifest.json"
BATCH_SIZE = 128


def _faiss_relevance(distance: float) -> float:
    """FAISS returns squared L2 distance. For unit-length embeddings cos = 1 - d^2 / 2."""
    return max(0.0, min(1.0, 1.0 - distance / 2.0))


class IndexNotFoundError(RuntimeError):
    pass


class IndexMismatchError(RuntimeError):
    pass


# ------------------------------------------------------------------ manifest
def manifest_path(settings: Settings) -> Path:
    return settings.index_dir / MANIFEST_NAME


def read_manifest(settings: Settings) -> Optional[Dict[str, Any]]:
    path = manifest_path(settings)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _write_manifest(settings: Settings, chunks: List[Document], total: Optional[int], merge: bool) -> None:
    previous = read_manifest(settings) if merge else None
    sources = sorted({c.metadata.get("source", "?") for c in chunks})
    if previous:
        sources = sorted(set(previous.get("sources", [])) | set(sources))
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "vector_store": settings.vector_store,
        "embedding_provider": settings.embedding_provider,
        "embedding_model": settings.resolved_embedding_model,
        "chunk_size_tokens": settings.chunk_size,
        "chunk_overlap_tokens": settings.chunk_overlap,
        "chunk_count": total if total is not None else len(chunks),
        "sources": sources,
    }
    settings.index_dir.mkdir(parents=True, exist_ok=True)
    manifest_path(settings).write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def index_exists(settings: Settings) -> bool:
    d = settings.index_dir
    if not d.exists():
        return False
    if settings.vector_store == "faiss":
        return (d / "index.faiss").exists()
    return manifest_path(settings).exists()


def check_index_compatibility(settings: Settings) -> None:
    """Fail fast if the index was built with a different embedding model."""
    manifest = read_manifest(settings)
    if not manifest:
        return
    built = (manifest.get("embedding_provider"), manifest.get("embedding_model"))
    current = (settings.embedding_provider, settings.resolved_embedding_model)
    if built != current:
        raise IndexMismatchError(
            f"The index was built with embeddings {built[0]}:{built[1]} but the current "
            f"configuration uses {current[0]}:{current[1]}. "
            f"Rebuild it with:  python ingest.py --rebuild"
        )


# ------------------------------------------------------------------ build / load
def _chroma(embeddings: Embeddings, settings: Settings) -> VectorStore:
    from langchain_chroma import Chroma

    settings.index_dir.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=embeddings,
        persist_directory=str(settings.index_dir),
        collection_metadata={"hnsw:space": "cosine"},
    )


def build_index(
    chunks: List[Document], embeddings: Embeddings, settings: Settings, rebuild: bool = False
) -> VectorStore:
    """Embed chunks and persist them.

    Without `rebuild`, each source in `chunks` replaces its previous version and
    all other sources are kept.
    """
    if not chunks:
        raise ValueError("No chunks to index")
    ids = [c.metadata["chunk_id"] for c in chunks]

    if rebuild and settings.index_dir.exists():
        logger.info("Removing existing index at %s", settings.index_dir)
        shutil.rmtree(settings.index_dir)

    sources = {c.metadata.get("source") for c in chunks}

    if settings.vector_store == "chroma":
        store = _chroma(embeddings, settings)
        old_ids = []
        for source in sources:
            old_ids += store.get(where={"source": source})["ids"]
        for i in range(0, len(chunks), BATCH_SIZE):
            store.add_documents(chunks[i : i + BATCH_SIZE], ids=ids[i : i + BATCH_SIZE])
            logger.info("Indexed %d/%d chunks", min(i + BATCH_SIZE, len(chunks)), len(chunks))
        # Delete outdated chunks only after the new ones are safely stored.
        stale = sorted(set(old_ids) - set(ids))
        if stale:
            store.delete(ids=stale)
            logger.info("Removed %d outdated chunks", len(stale))
        try:
            total = store._collection.count()  # type: ignore[attr-defined]
        except Exception:
            total = None
        _write_manifest(settings, chunks, total, merge=not rebuild)
        return store

    # FAISS
    from langchain_community.vectorstores import FAISS

    if not rebuild and index_exists(settings):
        store = load_index(embeddings, settings)
        old_ids = [
            doc_id for doc_id in store.index_to_docstore_id.values()
            if store.docstore.search(doc_id).metadata.get("source") in sources
        ]
        if old_ids:
            store.delete(old_ids)
        store.add_documents(chunks, ids=ids)
    else:
        store = FAISS.from_documents(
            chunks, embeddings, ids=ids, relevance_score_fn=_faiss_relevance
        )
    settings.index_dir.mkdir(parents=True, exist_ok=True)
    store.save_local(str(settings.index_dir))
    _write_manifest(settings, chunks, store.index.ntotal, merge=not rebuild)
    return store


def load_index(embeddings: Embeddings, settings: Settings) -> VectorStore:
    if not index_exists(settings):
        raise IndexNotFoundError(
            f"No {settings.vector_store} index found at {settings.index_dir}. "
            f"Build it first with:  python ingest.py"
        )
    if settings.vector_store == "chroma":
        return _chroma(embeddings, settings)

    from langchain_community.vectorstores import FAISS

    # The pickle is created locally by build_index(); never load an untrusted FAISS folder.
    return FAISS.load_local(
        str(settings.index_dir),
        embeddings,
        allow_dangerous_deserialization=True,
        relevance_score_fn=_faiss_relevance,
    )

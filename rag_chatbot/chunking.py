"""Step 2 - Chunking: overlapping, structure-aware splits with stable IDs."""
from __future__ import annotations

import hashlib
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHARS_PER_TOKEN = 4  # rule of thumb for English text; avoids a tokenizer download
_KEEP_METADATA = {
    "source", "source_type", "page", "title", "row", "start_index", "chunk_index", "chunk_id",
}


def split_documents(
    docs: List[Document], chunk_size: int = 512, chunk_overlap: int = 50
) -> List[Document]:
    """Split documents into overlapping chunks.

    `chunk_size` / `chunk_overlap` are expressed in tokens (approximated).
    Separators prefer Markdown headings and paragraph breaks before falling back to
    sentences and words, so chunks follow the document's own structure where possible.
    Every chunk gets a deterministic `chunk_id`, which makes re-ingestion idempotent.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size * CHARS_PER_TOKEN,
        chunk_overlap=chunk_overlap * CHARS_PER_TOKEN,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )
    chunks = splitter.split_documents(docs)

    seen: set = set()
    result: List[Document] = []
    counters: dict = {}
    for chunk in chunks:
        meta = {k: v for k, v in chunk.metadata.items() if k in _KEEP_METADATA and v is not None}
        key = (meta.get("source"), meta.get("page"))
        idx = counters.get(key, 0)
        counters[key] = idx + 1
        meta["chunk_index"] = idx
        digest = hashlib.sha1(
            f"{meta.get('source')}|{meta.get('page')}|{meta.get('row')}|"
            f"{meta.get('start_index')}|{chunk.page_content}".encode("utf-8")
        ).hexdigest()[:20]
        if digest in seen:  # exact duplicate (e.g. repeated CSV rows) -> skip
            continue
        seen.add(digest)
        meta["chunk_id"] = digest
        result.append(Document(page_content=chunk.page_content, metadata=meta))
    return result

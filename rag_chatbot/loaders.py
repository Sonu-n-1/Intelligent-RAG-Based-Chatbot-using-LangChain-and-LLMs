"""Step 1 - Document ingestion: PDFs, Markdown/TXT, CSV files and web pages."""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Iterable, List, Optional

from langchain_core.documents import Document

from .config import Settings
from .utils import import_attr

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md", ".csv"}


def _markdown_title(text: str) -> Optional[str]:
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return None


def load_file(path: Path, root: Optional[Path] = None) -> List[Document]:
    """Load one file into LangChain Documents with normalised metadata."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Unsupported file type: {path.name}")

    if suffix == ".pdf":
        loader_cls = import_attr("langchain_community.document_loaders", "PyPDFLoader", "pypdf")
        docs = loader_cls(str(path)).load()
        for d in docs:  # PyPDF pages are 0-indexed; humans count from 1
            d.metadata["page"] = int(d.metadata.get("page", 0)) + 1
    elif suffix in {".txt", ".md"}:
        from langchain_community.document_loaders import TextLoader

        docs = TextLoader(str(path), encoding="utf-8").load()
    else:  # .csv -> one Document per row
        from langchain_community.document_loaders import CSVLoader

        docs = CSVLoader(str(path), encoding="utf-8").load()

    source = path.relative_to(root).as_posix() if root and root in path.parents else path.name
    cleaned: List[Document] = []
    for d in docs:
        if not d.page_content.strip():
            continue
        d.metadata["source"] = source
        d.metadata["source_type"] = suffix.lstrip(".")
        if suffix == ".md":
            title = _markdown_title(d.page_content)
            if title:
                d.metadata["title"] = title
        cleaned.append(d)
    return cleaned


def iter_data_files(data_dir: Path) -> Iterable[Path]:
    for path in sorted(Path(data_dir).rglob("*")):
        if path.is_file() and not path.name.startswith(".") and path.suffix.lower() in SUPPORTED_SUFFIXES:
            yield path


def load_directory(data_dir: Path) -> List[Document]:
    data_dir = Path(data_dir)
    if not data_dir.exists():
        logger.warning("Data directory %s does not exist", data_dir)
        return []
    docs: List[Document] = []
    for path in iter_data_files(data_dir):
        try:
            loaded = load_file(path, root=data_dir)
            logger.info("Loaded %-32s -> %d document(s)", path.name, len(loaded))
            docs.extend(loaded)
        except Exception as exc:  # keep going; one bad file must not kill ingestion
            logger.error("Skipping %s: %s", path.name, exc)
    return docs


def read_urls_file(path: Path) -> List[str]:
    path = Path(path)
    if not path.exists():
        return []
    urls = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            urls.append(line)
    return urls


def load_urls(urls: Iterable[str]) -> List[Document]:
    """Scrape public web pages with LangChain's WebBaseLoader."""
    urls = list(urls)
    if not urls:
        return []
    os.environ.setdefault("USER_AGENT", "rag-chatbot/1.0")
    WebBaseLoader = import_attr(
        "langchain_community.document_loaders", "WebBaseLoader", "beautifulsoup4"
    )
    docs: List[Document] = []
    for url in urls:
        try:
            for d in WebBaseLoader(web_paths=[url]).load():
                if not d.page_content.strip():
                    continue
                title = d.metadata.get("title")
                d.metadata = {"source": url, "source_type": "web"}
                if title:
                    d.metadata["title"] = title
                docs.append(d)
            logger.info("Loaded web page %s", url)
        except Exception as exc:
            logger.error("Skipping %s: %s", url, exc)
    return docs


def load_all(settings: Settings, include_urls: bool = True) -> List[Document]:
    docs = load_directory(settings.data_dir)
    if include_urls:
        docs.extend(load_urls(read_urls_file(settings.urls_file)))
    return docs

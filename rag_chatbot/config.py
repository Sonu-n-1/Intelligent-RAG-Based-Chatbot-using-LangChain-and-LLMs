"""Central configuration.

Every setting can be overridden with an environment variable or a `.env` file
(see `.env.example`). `Settings` is immutable; use `with_overrides()` to derive
a modified copy (the Streamlit sidebar does this).
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Silence the harmless "unauthenticated requests to the HF Hub" notice (a token is optional).
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

LLM_PROVIDERS = ("ollama", "groq", "openai", "gemini", "fake")
EMBEDDING_PROVIDERS = ("huggingface", "openai", "ollama", "fake")
VECTOR_STORES = ("chroma", "faiss")
SEARCH_TYPES = ("similarity", "mmr")

DEFAULT_LLM_MODELS = {
    "ollama": "llama3.1:8b",
    "groq": "openai/gpt-oss-20b",
    "openai": "gpt-4o-mini",
    "gemini": "gemini-2.5-flash",
    "fake": "offline-demo",
}
DEFAULT_EMBEDDING_MODELS = {
    "huggingface": "sentence-transformers/all-MiniLM-L6-v2",
    "openai": "text-embedding-3-small",
    "ollama": "nomic-embed-text",
    "fake": "hashing-384",
}


def _env(name: str, default: Optional[str] = None) -> Optional[str]:
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    return int(raw) if raw is not None else default


def _env_float(name: str, default: float) -> float:
    raw = _env(name)
    return float(raw) if raw is not None else default


def _env_path(name: str, default: str) -> Path:
    path = Path(_env(name, default) or default).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(frozen=True)
class Settings:
    # --- LLM ---
    llm_provider: str = "ollama"
    llm_model: Optional[str] = None
    temperature: float = 0.1
    ollama_base_url: str = "http://localhost:11434"
    # --- Embeddings ---
    embedding_provider: str = "huggingface"
    embedding_model: Optional[str] = None
    # --- Vector store ---
    vector_store: str = "chroma"
    persist_dir: Path = PROJECT_ROOT / "vectorstore"
    collection_name: str = "knowledge_base"
    # --- Ingestion ---
    data_dir: Path = PROJECT_ROOT / "data" / "raw"
    urls_file: Path = PROJECT_ROOT / "data" / "urls.txt"
    chunk_size: int = 200      # tokens (approx. 4 chars); all-MiniLM-L6-v2 reads at most 256
    chunk_overlap: int = 40    # tokens
    # --- Retrieval ---
    top_k: int = 4
    search_type: str = "similarity"
    min_relevance: float = 0.0
    max_history_turns: int = 3
    # --- Persona ---
    assistant_name: str = "Lakeview Campus Assistant"
    knowledge_domain: str = (
        "Lakeview Institute of Technology policies, regulations and student services"
    )

    # ------------------------------------------------------------------ #
    @classmethod
    def from_env(cls) -> "Settings":
        d = cls()
        return cls(
            llm_provider=(_env("LLM_PROVIDER", d.llm_provider) or d.llm_provider).lower(),
            llm_model=_env("LLM_MODEL"),
            temperature=_env_float("LLM_TEMPERATURE", d.temperature),
            ollama_base_url=_env("OLLAMA_BASE_URL", d.ollama_base_url) or d.ollama_base_url,
            embedding_provider=(
                _env("EMBEDDING_PROVIDER", d.embedding_provider) or d.embedding_provider
            ).lower(),
            embedding_model=_env("EMBEDDING_MODEL"),
            vector_store=(_env("VECTOR_STORE", d.vector_store) or d.vector_store).lower(),
            persist_dir=_env_path("PERSIST_DIR", "vectorstore"),
            collection_name=_env("COLLECTION_NAME", d.collection_name) or d.collection_name,
            data_dir=_env_path("DATA_DIR", "data/raw"),
            urls_file=_env_path("URLS_FILE", "data/urls.txt"),
            chunk_size=_env_int("CHUNK_SIZE", d.chunk_size),
            chunk_overlap=_env_int("CHUNK_OVERLAP", d.chunk_overlap),
            top_k=_env_int("TOP_K", d.top_k),
            search_type=(_env("SEARCH_TYPE", d.search_type) or d.search_type).lower(),
            min_relevance=_env_float("MIN_RELEVANCE", d.min_relevance),
            max_history_turns=_env_int("MAX_HISTORY_TURNS", d.max_history_turns),
            assistant_name=_env("ASSISTANT_NAME", d.assistant_name) or d.assistant_name,
            knowledge_domain=_env("KNOWLEDGE_DOMAIN", d.knowledge_domain) or d.knowledge_domain,
        )

    def with_overrides(self, **overrides: Any) -> "Settings":
        """Return a copy with the non-None overrides applied."""
        return replace(self, **{k: v for k, v in overrides.items() if v is not None})

    # ------------------------------------------------------------------ #
    @property
    def resolved_llm_model(self) -> str:
        return self.llm_model or DEFAULT_LLM_MODELS[self.llm_provider]

    @property
    def resolved_embedding_model(self) -> str:
        return self.embedding_model or DEFAULT_EMBEDDING_MODELS[self.embedding_provider]

    @property
    def index_dir(self) -> Path:
        return Path(self.persist_dir) / self.vector_store

    def validate(self) -> "Settings":
        def check(value: str, allowed: tuple, label: str) -> None:
            if value not in allowed:
                raise ValueError(f"Invalid {label} '{value}'. Choose one of: {', '.join(allowed)}")

        check(self.llm_provider, LLM_PROVIDERS, "LLM_PROVIDER")
        check(self.embedding_provider, EMBEDDING_PROVIDERS, "EMBEDDING_PROVIDER")
        check(self.vector_store, VECTOR_STORES, "VECTOR_STORE")
        check(self.search_type, SEARCH_TYPES, "SEARCH_TYPE")
        if self.chunk_size <= 0:
            raise ValueError("CHUNK_SIZE must be positive")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_SIZE")
        if self.top_k < 1:
            raise ValueError("TOP_K must be at least 1")
        return self

    def describe(self) -> Dict[str, Any]:
        return {
            "llm": f"{self.llm_provider}:{self.resolved_llm_model}",
            "embeddings": f"{self.embedding_provider}:{self.resolved_embedding_model}",
            "vector_store": self.vector_store,
            "chunking": f"{self.chunk_size} tokens / {self.chunk_overlap} overlap",
            "retrieval": f"{self.search_type}, top_k={self.top_k}",
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env().validate()

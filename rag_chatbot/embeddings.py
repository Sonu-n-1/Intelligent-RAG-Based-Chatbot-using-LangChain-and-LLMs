"""Step 3 - Embeddings: pluggable providers behind one factory."""
from __future__ import annotations

import hashlib
import math
import re
from typing import List

from langchain_core.embeddings import Embeddings

from .config import Settings
from .utils import import_attr, require_env

_STOPWORDS = {
    "a", "an", "the", "of", "to", "in", "on", "for", "and", "or", "is", "are", "was", "were",
    "be", "by", "at", "as", "it", "this", "that", "with", "from", "do", "does", "what", "how",
    "i", "my", "me", "can", "will", "per", "if",
}


class HashingEmbeddings(Embeddings):
    """Deterministic bag-of-words hashing embeddings (no model download, no network).

    Used for unit tests, CI and the offline demo mode. Retrieval is lexical, so it is
    NOT a substitute for a real embedding model in production.
    """

    def __init__(self, dim: int = 384):
        self.dim = dim

    @staticmethod
    def _tokens(text: str) -> List[str]:
        out = []
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            if tok in _STOPWORDS:
                continue
            if len(tok) > 3 and tok.endswith("s"):
                tok = tok[:-1]
            out.append(tok)
        return out

    def _bucket(self, token: str) -> int:
        return int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % self.dim

    def _embed(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        toks = self._tokens(text)
        for tok in toks:
            vec[self._bucket(tok)] += 1.0
        for a, b in zip(toks, toks[1:]):
            vec[self._bucket(f"{a}_{b}")] += 0.5
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)


def get_embeddings(settings: Settings) -> Embeddings:
    provider = settings.embedding_provider
    model = settings.resolved_embedding_model

    if provider == "huggingface":
        HuggingFaceEmbeddings = import_attr(
            "langchain_huggingface", "HuggingFaceEmbeddings", "langchain-huggingface sentence-transformers"
        )
        return HuggingFaceEmbeddings(
            model_name=model, encode_kwargs={"normalize_embeddings": True}
        )
    if provider == "ollama":
        OllamaEmbeddings = import_attr("langchain_ollama", "OllamaEmbeddings", "langchain-ollama")
        return OllamaEmbeddings(model=model, base_url=settings.ollama_base_url)
    if provider == "openai":
        require_env("OPENAI_API_KEY", "Get a key at https://platform.openai.com")
        OpenAIEmbeddings = import_attr("langchain_openai", "OpenAIEmbeddings", "langchain-openai")
        return OpenAIEmbeddings(model=model)
    if provider == "fake":
        return HashingEmbeddings()
    raise ValueError(f"Unknown embedding provider: {provider}")

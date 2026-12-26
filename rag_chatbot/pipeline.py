"""Steps 5-7 - Query processing, augmented prompting and grounded generation."""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable
from langchain_core.vectorstores import VectorStore

from .config import Settings, get_settings
from .embeddings import get_embeddings
from .llm import get_chat_model
from .prompts import CONDENSE_PROMPT, NO_ANSWER, QA_PROMPT
from .vectorstore import check_index_compatibility, load_index

logger = logging.getLogger(__name__)

HistoryItem = Union[Dict[str, str], Tuple[str, str]]

_THINK_OPEN, _THINK_CLOSE = "<think>", "</think>"


def strip_think(text: str) -> str:
    """Remove reasoning blocks that some models (DeepSeek-R1, Qwen3, ...) put in the answer."""
    if _THINK_CLOSE in text and _THINK_OPEN not in text:  # only a closing tag was emitted
        text = text.split(_THINK_CLOSE)[-1]
    return re.sub(r"<think>.*?</think>\s*", "", text, flags=re.S).strip()


def _partial_suffix(buf: str, tag: str) -> int:
    for k in range(min(len(tag) - 1, len(buf)), 0, -1):
        if buf.endswith(tag[:k]):
            return k
    return 0


def strip_think_stream(tokens: Iterator[str]) -> Iterator[str]:
    """Streaming version of strip_think (handles tags split across chunks)."""
    buf, in_think, trim = "", False, False  # trim: drop whitespace right after </think>

    def emit(text: str) -> str:
        nonlocal trim
        if trim:
            text = text.lstrip()
            if text:
                trim = False
        return text

    for tok in tokens:
        buf += tok
        while True:
            if in_think:
                end = buf.find(_THINK_CLOSE)
                if end == -1:
                    buf = buf[-(len(_THINK_CLOSE) - 1):]
                    break
                buf, in_think, trim = buf[end + len(_THINK_CLOSE):], False, True
            else:
                start = buf.find(_THINK_OPEN)
                if start == -1:
                    keep = _partial_suffix(buf, _THINK_OPEN)
                    out, buf = emit(buf[: len(buf) - keep]), buf[len(buf) - keep:]
                    if out:
                        yield out
                    break
                out = emit(buf[:start])
                if out:
                    yield out
                buf, in_think = buf[start + len(_THINK_OPEN):], True
    if buf and not in_think:
        out = emit(buf)
        if out:
            yield out


def explain_error(exc: Exception, settings: Settings) -> str:
    """Turn raw provider errors into an actionable message."""
    msg, low = str(exc), str(exc).lower()
    provider, model = settings.llm_provider, settings.resolved_llm_model
    if "model_not_found" in low or "decommissioned" in low or (
        "model" in low and ("does not exist" in low or "not found" in low)
    ):
        extra = "  Run `ollama pull " + model + "`." if provider == "ollama" else (
            "  Run `python doctor.py --list-groq-models` to see the models your key can use."
            if provider == "groq" else "")
        return (f"The model '{model}' is not available for provider '{provider}'. Set LLM_MODEL in "
                f".env to a current model name and restart.{extra}")
    if "invalid_api_key" in low or "401" in low or "authentication" in low or "incorrect api key" in low:
        return f"The API key for '{provider}' was rejected. Check the key in .env (no quotes or spaces)."
    if "429" in low or "rate limit" in low or "rate_limit" in low:
        return "Rate limit reached on the provider's free tier. Wait a minute and try again."
    if provider == "ollama" and ("connection" in low or "refused" in low or "connect" in low):
        return "Cannot reach Ollama. Start the Ollama app (or `ollama serve`) and make sure the model is pulled."
    return msg


@dataclass
class SourceChunk:
    index: int                     # 1-based citation number used in the answer
    source: str
    content: str
    page: Optional[int] = None
    title: Optional[str] = None
    score: Optional[float] = None  # relevance in [0, 1] when available

    @property
    def label(self) -> str:
        return f"{self.source}, page {self.page}" if self.page else self.source

    @property
    def snippet(self) -> str:
        text = " ".join(self.content.split())
        return text if len(text) <= 320 else text[:317] + "..."

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index, "source": self.source, "page": self.page,
            "title": self.title, "score": self.score, "content": self.content,
        }


@dataclass
class PreparedQuery:
    question: str
    standalone_question: str
    sources: List[SourceChunk]
    history_text: str
    context: str
    refuse: bool = False  # True when nothing relevant was retrieved


@dataclass
class RAGResponse:
    answer: str
    sources: List[SourceChunk]
    standalone_question: str
    latency_s: float = 0.0

    @property
    def contexts(self) -> List[str]:
        return [s.content for s in self.sources]


def format_history(history: Optional[Sequence[HistoryItem]], max_turns: int) -> str:
    if not history:
        return ""
    pairs = []
    for item in history:
        role, content = (item["role"], item["content"]) if isinstance(item, dict) else item
        pairs.append((role, content))
    lines = []
    for role, content in pairs[-max_turns * 2 :]:
        content = " ".join(str(content).split())
        if len(content) > 800:
            content = content[:800] + "..."
        lines.append(f"{'User' if role == 'user' else 'Assistant'}: {content}")
    return "\n".join(lines)


def format_context(sources: Sequence[SourceChunk]) -> str:
    return "\n\n".join(f"[{s.index}] (source: {s.label})\n{s.content}" for s in sources)


class RAGPipeline:
    """Retrieve relevant chunks, build a grounded prompt, and generate an answer."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        vectorstore: Optional[VectorStore] = None,
        llm: Optional[Runnable] = None,
        embeddings: Optional[Embeddings] = None,
    ):
        self.settings = (settings or get_settings()).validate()
        if vectorstore is None:
            check_index_compatibility(self.settings)
            vectorstore = load_index(embeddings or get_embeddings(self.settings), self.settings)
        self.vectorstore = vectorstore
        self.llm = llm or get_chat_model(self.settings)

        qa_prompt = QA_PROMPT.partial(
            assistant_name=self.settings.assistant_name,
            knowledge_domain=self.settings.knowledge_domain,
            no_answer=NO_ANSWER,
        )
        parser = StrOutputParser()
        self._qa_chain = qa_prompt | self.llm | parser
        self._condense_chain = CONDENSE_PROMPT | self.llm | parser

    # ---------------------------------------------------------------- retrieval
    def retrieve(self, query: str) -> List[SourceChunk]:
        s = self.settings
        pairs: List[Tuple[Document, Optional[float]]]
        if s.search_type == "mmr":
            docs = self.vectorstore.max_marginal_relevance_search(
                query, k=s.top_k, fetch_k=max(20, s.top_k * 4)
            )
            pairs = [(d, None) for d in docs]
        else:
            try:
                pairs = self.vectorstore.similarity_search_with_relevance_scores(query, k=s.top_k)
            except Exception as exc:  # some stores/embeddings cannot normalise scores
                logger.warning("Relevance scores unavailable (%s); falling back", exc)
                pairs = [(d, None) for d in self.vectorstore.similarity_search(query, k=s.top_k)]

        if s.min_relevance > 0:
            pairs = [(d, sc) for d, sc in pairs if sc is None or sc >= s.min_relevance]

        return [
            SourceChunk(
                index=i,
                source=str(d.metadata.get("source", "unknown")),
                content=d.page_content,
                page=d.metadata.get("page"),
                title=d.metadata.get("title"),
                score=None if sc is None else float(sc),
            )
            for i, (d, sc) in enumerate(pairs, start=1)
        ]

    # ---------------------------------------------------------------- generation
    def _condense(self, question: str, history_text: str) -> str:
        try:
            rewritten = strip_think(self._condense_chain.invoke(
                {"question": question, "chat_history": history_text}
            ))
            rewritten = re.sub(r"^(standalone question:)\s*", "", rewritten, flags=re.I)
            return rewritten or question
        except Exception as exc:
            logger.warning("Query rewriting failed (%s); using the original question", exc)
            return question

    def prepare(
        self, question: str, history: Optional[Sequence[HistoryItem]] = None
    ) -> PreparedQuery:
        """Steps 5-6: rewrite the query, retrieve chunks and assemble the context."""
        question = question.strip()
        if not question:
            raise ValueError("Question is empty")
        history_text = format_history(history, self.settings.max_history_turns)
        standalone = self._condense(question, history_text) if history_text else question
        sources = self.retrieve(standalone)
        return PreparedQuery(
            question=question,
            standalone_question=standalone,
            sources=sources,
            history_text=history_text,
            context=format_context(sources),
            refuse=not sources,
        )

    def _inputs(self, prepared: PreparedQuery) -> Dict[str, str]:
        return {
            "question": prepared.question,
            "context": prepared.context,
            "chat_history": prepared.history_text or "(none)",
        }

    def generate_stream(self, prepared: PreparedQuery) -> Iterator[str]:
        """Step 7: stream the grounded answer token by token."""
        if prepared.refuse:
            yield NO_ANSWER
            return
        yield from strip_think_stream(self._qa_chain.stream(self._inputs(prepared)))

    def generate(self, prepared: PreparedQuery) -> str:
        if prepared.refuse:
            return NO_ANSWER
        return strip_think(self._qa_chain.invoke(self._inputs(prepared)))

    def ask(
        self, question: str, history: Optional[Sequence[HistoryItem]] = None
    ) -> RAGResponse:
        started = time.time()
        prepared = self.prepare(question, history)
        answer = self.generate(prepared)
        return RAGResponse(
            answer=answer,
            sources=prepared.sources,
            standalone_question=prepared.standalone_question,
            latency_s=time.time() - started,
        )

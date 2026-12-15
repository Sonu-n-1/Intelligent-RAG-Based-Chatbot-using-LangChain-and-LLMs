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
            rewritten = self._condense_chain.invoke(
                {"question": question, "chat_history": history_text}
            ).strip()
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
        for token in self._qa_chain.stream(self._inputs(prepared)):
            yield token

    def generate(self, prepared: PreparedQuery) -> str:
        if prepared.refuse:
            return NO_ANSWER
        return self._qa_chain.invoke(self._inputs(prepared)).strip()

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

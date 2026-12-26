"""Streamlit chat UI.  Run with:  streamlit run app.py"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import streamlit as st
from streamlit import runtime

# `python app.py` (or the VS Code Run button) cannot serve a page: hand over to run.py.
if __name__ == "__main__" and not runtime.exists():
    launcher = subprocess.Popen([sys.executable, str(Path(__file__).with_name("run.py"))])
    while True:
        try:
            sys.exit(launcher.wait())
        except KeyboardInterrupt:
            pass  # run.py receives Ctrl+C too and shuts the app down

from rag_chatbot.config import LLM_PROVIDERS, Settings
from rag_chatbot.ingestion import NoDocumentsError, ingest
from rag_chatbot.pipeline import RAGPipeline, SourceChunk, explain_error
from rag_chatbot.vectorstore import (
    IndexMismatchError,
    IndexNotFoundError,
    index_exists,
    read_manifest,
)

EXAMPLE_QUESTIONS = [
    "What is the minimum attendance needed to sit the end-semester exam?",
    "How much is the library fine for a late book?",
    "Who qualifies for the need-based scholarship?",
    "What CGPA do I need to sit for campus placements?",
    "How many devices can I connect to the campus Wi-Fi?",
]

base = Settings.from_env()
st.set_page_config(page_title=base.assistant_name, page_icon="🎓", layout="wide")


@st.cache_resource(show_spinner="Loading knowledge base and models...")
def load_pipeline(provider: str, model: str, top_k: int, temperature: float,
                  search_type: str, index_version: int) -> RAGPipeline:
    settings = Settings.from_env().with_overrides(
        llm_provider=provider, llm_model=model or None, top_k=top_k,
        temperature=temperature, search_type=search_type,
    )
    return RAGPipeline(settings)


def render_sources(sources) -> None:
    if not sources:
        return
    with st.expander(f"📚 Sources ({len(sources)})"):
        for s in sources:
            s = s if isinstance(s, SourceChunk) else SourceChunk(**{k: v for k, v in s.items()})
            score = f" · relevance {s.score:.2f}" if s.score is not None else ""
            st.markdown(f"**[{s.index}] {s.label}**{score}")
            st.caption(s.snippet)


# ------------------------------------------------------------------ state
st.session_state.setdefault("messages", [])
st.session_state.setdefault("index_version", 0)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title(f"🎓 {base.assistant_name}")
    st.caption(f"Answers grounded in: {base.knowledge_domain}")

    st.subheader("Model")
    provider = st.selectbox("LLM provider", LLM_PROVIDERS,
                            index=LLM_PROVIDERS.index(base.llm_provider))
    model = st.text_input("Model (blank = default)", value=base.llm_model or "")
    top_k = st.slider("Chunks retrieved (top-k)", 1, 10, base.top_k)
    temperature = st.slider("Temperature", 0.0, 1.0, float(base.temperature), 0.05)
    search_type = st.radio("Retrieval", ["similarity", "mmr"],
                           index=0 if base.search_type == "similarity" else 1, horizontal=True)

    st.subheader("Knowledge base")
    manifest = read_manifest(base) if index_exists(base) else None
    if manifest:
        st.success(f"{manifest['chunk_count']} chunks · {len(manifest['sources'])} files")
        st.caption(f"Embeddings: {manifest['embedding_provider']}:{manifest['embedding_model']}")
    else:
        st.warning("No index yet.")

    uploads = st.file_uploader("Add documents", type=["pdf", "txt", "md", "csv"],
                               accept_multiple_files=True)
    c1, c2 = st.columns(2)
    if c1.button("Add files", disabled=not uploads, width="stretch"):
        target = base.data_dir / "uploads"
        target.mkdir(parents=True, exist_ok=True)
        saved = []
        for f in uploads:
            path = target / Path(f.name).name
            path.write_bytes(f.getbuffer())
            saved.append(path)
        with st.spinner("Embedding and indexing..."):
            try:
                rep = ingest(base, rebuild=False, paths=saved)
                st.session_state.index_version += 1
                st.toast(f"Added {rep.chunks} chunks")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
    if c2.button("Rebuild all", width="stretch"):
        with st.spinner("Rebuilding index..."):
            try:
                rep = ingest(base, rebuild=True)
                st.session_state.index_version += 1
                st.toast(f"Indexed {rep.chunks} chunks from {rep.documents} documents")
                st.rerun()
            except (NoDocumentsError, Exception) as exc:
                st.error(str(exc))

    st.subheader("Try asking")
    for q in EXAMPLE_QUESTIONS:
        if st.button(q, width="stretch"):
            st.session_state.queued = q
    if st.button("🗑️ Clear conversation", width="stretch"):
        st.session_state.messages = []
        st.rerun()

# ------------------------------------------------------------------ main
st.header("Ask about campus policies")

if not index_exists(base):
    st.info("The knowledge base is empty. Use **Rebuild all** in the sidebar "
            "(or run `python ingest.py`) to index the documents in `data/raw/`.")
    st.stop()

try:
    pipeline = load_pipeline(provider, model, top_k, temperature, search_type,
                             st.session_state.index_version)
except (IndexNotFoundError, IndexMismatchError, RuntimeError, ValueError) as exc:
    st.error(str(exc))
    st.stop()

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        render_sources(m.get("sources"))

prompt = st.chat_input("Ask a question about the documents...") or st.session_state.pop("queued", None)
if prompt:
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        try:
            prepared = pipeline.prepare(prompt, history)
            answer = st.write_stream(pipeline.generate_stream(prepared))
            render_sources(prepared.sources)
            st.session_state.messages.append({
                "role": "assistant", "content": answer,
                "sources": [s.to_dict() for s in prepared.sources],
            })
        except Exception as exc:
            st.error(f"Could not generate an answer: {explain_error(exc, pipeline.settings)}")

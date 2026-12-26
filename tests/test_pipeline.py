import pytest

from rag_chatbot.chunking import split_documents
from rag_chatbot.config import Settings
from rag_chatbot.evaluation import load_qa_pairs, retrieval_metrics, run_pipeline
from rag_chatbot.ingestion import ingest
from rag_chatbot.loaders import load_directory
from rag_chatbot.pipeline import RAGPipeline
from rag_chatbot.prompts import NO_ANSWER
from rag_chatbot.vectorstore import IndexMismatchError, IndexNotFoundError, check_index_compatibility
from langchain_core.documents import Document


def test_loaders_cover_all_formats(settings):
    docs = load_directory(settings.data_dir)
    types = {d.metadata["source_type"] for d in docs}
    assert {"md", "pdf", "csv"} <= types
    pdf_pages = [d.metadata["page"] for d in docs if d.metadata["source_type"] == "pdf"]
    assert min(pdf_pages) == 1  # pages are 1-indexed


def test_chunking_overlap_and_ids():
    text = " ".join(f"Sentence number {i} talks about policy." for i in range(400))
    doc = Document(page_content=text, metadata={"source": "x.md", "source_type": "md"})
    chunks = split_documents([doc], chunk_size=100, chunk_overlap=20)
    assert len(chunks) > 3
    assert all(len(c.page_content) <= 100 * 4 for c in chunks)
    ids = [c.metadata["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))
    # deterministic: same input -> same ids
    assert ids == [c.metadata["chunk_id"] for c in split_documents([doc], 100, 20)]
    # consecutive chunks overlap
    assert chunks[0].page_content[-40:].strip()[:20] in chunks[1].page_content


def test_ingest_and_ask_offline(settings):
    report = ingest(settings, rebuild=True)
    assert report.chunks > 10 and "student_handbook.md" in report.sources
    pipe = RAGPipeline(settings)
    resp = pipe.ask("What is the minimum attendance required for the end-semester exam?")
    assert resp.sources, "retrieval returned nothing"
    assert resp.sources[0].source == "student_handbook.md"
    assert resp.answer and "75%" in resp.sources[0].content
    assert [s.index for s in resp.sources] == list(range(1, len(resp.sources) + 1))


def test_reingest_is_idempotent(settings):
    first = ingest(settings, rebuild=True)
    pipe = RAGPipeline(settings)
    count = pipe.vectorstore._collection.count()
    ingest(settings, rebuild=False)
    assert RAGPipeline(settings).vectorstore._collection.count() == count == first.chunks


def test_streaming_matches_generate(settings):
    ingest(settings, rebuild=True)
    pipe = RAGPipeline(settings)
    prepared = pipe.prepare("How much is the library fine per day?")
    streamed = "".join(pipe.generate_stream(prepared))
    assert streamed.strip() == pipe.generate(prepared).strip()


def test_history_is_condensed(settings):
    ingest(settings, rebuild=True)
    pipe = RAGPipeline(settings)
    history = [{"role": "user", "content": "Tell me about library fines"},
               {"role": "assistant", "content": "Overdue books cost Rs 2 per day."}]
    prepared = pipe.prepare("And for lost books?", history)
    assert "User: Tell me about library fines" in prepared.history_text
    assert prepared.sources


def test_min_relevance_forces_abstention(settings):
    ingest(settings, rebuild=True)
    strict = settings.with_overrides(min_relevance=0.99)
    pipe = RAGPipeline(strict)
    resp = pipe.ask("Who won the cricket world cup in 2011?")
    assert resp.answer == NO_ANSWER and not resp.sources


def test_faiss_backend(settings):
    faiss_settings = settings.with_overrides(vector_store="faiss")
    ingest(faiss_settings, rebuild=True)
    resp = RAGPipeline(faiss_settings).ask("What is the hostel mess fee?")
    assert any(s.source == "hostel_rules.md" and "4,200" in s.content for s in resp.sources)


def test_missing_index_and_mismatch(settings):
    with pytest.raises(IndexNotFoundError):
        RAGPipeline(settings)
    ingest(settings, rebuild=True)
    with pytest.raises(IndexMismatchError):
        check_index_compatibility(settings.with_overrides(embedding_model="another-model"))


def test_config_validation():
    with pytest.raises(ValueError):
        Settings(llm_provider="nope").validate()
    with pytest.raises(ValueError):
        Settings(chunk_size=100, chunk_overlap=100).validate()


def test_eval_harness_retrieval_metrics(settings):
    from pathlib import Path
    ingest(settings, rebuild=True)
    pairs = load_qa_pairs(Path(__file__).resolve().parent.parent / "eval" / "qa_pairs.json")
    assert len([p for p in pairs if p["answerable"]]) >= 10  # assignment requirement
    rows = run_pipeline(RAGPipeline(settings), pairs)
    metrics = retrieval_metrics(rows)
    assert metrics["hit_rate@k"] >= 0.7


def test_strip_think_blocks():
    from rag_chatbot.pipeline import strip_think, strip_think_stream
    raw = "<think>hidden reasoning</think>\nThe fine is Rs 2 per day [1]."
    assert strip_think(raw) == "The fine is Rs 2 per day [1]."
    assert strip_think("no tags here") == "no tags here"
    # tags split across arbitrary chunk boundaries
    chunks = ["<th", "ink>secret ", "stuff</thi", "nk>", "\nAnswer ", "is 75%", " [1]"]
    assert "".join(strip_think_stream(iter(chunks))) == "Answer is 75% [1]"
    assert "".join(strip_think_stream(iter(["plain ", "text <", "b> ok"]))) == "plain text <b> ok"


def test_explain_error_is_actionable():
    from rag_chatbot.pipeline import explain_error
    s = Settings(llm_provider="groq")
    msg = explain_error(RuntimeError("Error code: 404 - model_not_found"), s)
    assert "LLM_MODEL" in msg and "doctor.py" in msg
    assert "rate limit" in explain_error(RuntimeError("429 Too Many Requests rate limit"), s).lower()


def test_streamlit_config_opens_browser():
    from pathlib import Path
    cfg = (Path(__file__).resolve().parent.parent / ".streamlit" / "config.toml").read_text()
    assert "headless = true" not in cfg  # regression: this stopped the browser from opening


@pytest.mark.parametrize("backend", ["chroma", "faiss"])
def test_edit_replaces_old_chunks_and_keeps_other_files(settings, tmp_path, backend):
    data = tmp_path / "docs"
    data.mkdir()
    (data / "fine.md").write_text("The library fine is 2 rupees per day.", encoding="utf-8")
    (data / "mess.md").write_text("The mess fee is 4200 rupees.", encoding="utf-8")
    s = settings.with_overrides(vector_store=backend, data_dir=data)
    ingest(s, rebuild=True)

    (data / "fine.md").write_text("The library fine is 5 rupees per day.", encoding="utf-8")
    ingest(s, paths=[data / "fine.md"])  # same call the upload button makes

    contents = [c.content for c in RAGPipeline(s.with_overrides(top_k=10)).retrieve("fee fine")]
    assert sorted(contents) == [
        "The library fine is 5 rupees per day.",
        "The mess fee is 4200 rupees.",
    ]


def test_long_chunks_are_reported():
    from rag_chatbot.ingestion import warn_if_truncated

    class Tokenizer:
        def encode(self, text):
            return text.split()

    class Model:
        tokenizer, max_seq_length = Tokenizer(), 3

    class Embeddings:
        _client = Model()

    chunks = [Document(page_content="a b"), Document(page_content="a b c d")]
    assert warn_if_truncated(chunks, Embeddings()) == 1


def test_launcher_skips_busy_port():
    import socket
    from run import free_port

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        busy = sock.getsockname()[1]
        assert free_port(busy) != busy

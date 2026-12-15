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
    assert resp.sources[0].source == "hostel_rules.md"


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

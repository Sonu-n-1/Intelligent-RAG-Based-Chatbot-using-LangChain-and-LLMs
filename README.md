# Intelligent RAG Chatbot (LangChain + LLMs)

A production-style **Retrieval-Augmented Generation** chatbot that answers questions from *your own documents* instead of guessing. It ingests PDFs, Markdown/TXT, CSVs and web pages, indexes them in a persistent vector store, retrieves the most relevant passages for each question, and has an LLM write a **grounded, cited** answer - or admit it doesn't know.

The bundled demo knowledge base is a fictional college's policy set (attendance, library, hostel, fees, placements...). Swap in your own documents to repurpose it.

![Architecture](docs/architecture.svg)

## Features

- **Full 8-step pipeline:** load → chunk → embed → index → retrieve → augment → generate → UI
- **Pluggable backends** via `.env`: LLM (Ollama · Groq · OpenAI · Gemini), embeddings (sentence-transformers · Ollama/Nomic · OpenAI), vector store (ChromaDB · FAISS)
- **Grounded answers** with numbered citations `[1]`, source file/page and relevance score in the UI; fixed refusal when the context lacks the answer
- **Conversation-aware:** follow-ups ("and for lost books?") are rewritten into standalone queries before retrieval
- **Streaming** Streamlit chat, plus a CLI; upload new documents from the sidebar
- **Reproducible index:** deterministic chunk IDs, idempotent re-ingestion, `manifest.json`, embedding-model mismatch guard
- **Evaluation harness:** 16 Q&A pairs (14 answerable, 2 out-of-scope); retrieval hit-rate/MRR/abstention + **RAGAS** faithfulness & answer relevancy
- **Quality tooling:** pytest suite that runs fully offline, GitHub Actions CI, Dockerfile + compose

## Quick start

Requires **Python 3.10+**.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                    # then pick an LLM backend (below)
python ingest.py                                        # builds the vector index from data/raw/
streamlit run app.py                                    # open http://localhost:8501
```

The first `ingest.py` run downloads the small embedding model (`all-MiniLM-L6-v2`, ~90 MB) once.

### Choose an LLM backend (set in `.env`)

| Backend | Cost | Setup |
|---|---|---|
| **Ollama** (default) | Free, local | Install from [ollama.com](https://ollama.com), then `ollama pull llama3.1:8b` |
| **Groq** | Free tier | `LLM_PROVIDER=groq`, `GROQ_API_KEY=...` from [console.groq.com](https://console.groq.com) |
| **Google Gemini** | Free tier | `LLM_PROVIDER=gemini`, `GOOGLE_API_KEY=...` from [ai.google.dev](https://ai.google.dev) |
| **OpenAI** | Paid | `LLM_PROVIDER=openai`, `OPENAI_API_KEY=...` (set `LLM_MODEL=gpt-4o` if desired) |

Model names change over time. If a provider reports "model not found", set `LLM_MODEL` to a current name from its docs.

### Fully offline smoke test (no downloads, no keys)

```bash
LLM_PROVIDER=fake EMBEDDING_PROVIDER=fake python ingest.py --rebuild
LLM_PROVIDER=fake EMBEDDING_PROVIDER=fake python cli.py --ask "minimum attendance?" --show-sources
```
`fake` mode uses lexical hashing embeddings and an extractive stand-in for the LLM. It exists to verify wiring, run tests and CI - **its answer quality is not representative**.

## Usage

```bash
streamlit run app.py                         # chat UI with sources, uploads, model controls
python cli.py                                # interactive terminal chat (/sources /clear /quit)
python cli.py --ask "What is the library fine?" --show-sources
python ingest.py --rebuild                   # re-index from scratch
python ingest.py --vector-store faiss        # use FAISS instead of Chroma
python ingest.py --embedding-provider ollama # e.g. Nomic embeddings via `ollama pull nomic-embed-text`
```

### Bring your own knowledge base

1. Delete the sample files in `data/raw/` and add your PDFs / `.md` / `.txt` / `.csv` (sub-folders are fine).
2. Optionally list web pages in `data/urls.txt` (one URL per line).
3. Update `ASSISTANT_NAME` and `KNOWLEDGE_DOMAIN` in `.env` so the prompt describes your domain.
4. `python ingest.py --rebuild`

Changing the **embedding model** requires a rebuild; the app refuses to mix them and tells you so.

## Configuration reference

All variables live in `.env` (see `.env.example` for comments).

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` / `LLM_MODEL` | `ollama` / provider default | Generation backend and model |
| `LLM_TEMPERATURE` | `0.1` | Keep low for factual Q&A |
| `EMBEDDING_PROVIDER` / `EMBEDDING_MODEL` | `huggingface` / MiniLM | Embedding backend and model |
| `VECTOR_STORE` | `chroma` | `chroma` (incremental) or `faiss` (rebuilt each ingest) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `512` / `50` | Tokens (approximated as 4 chars each) |
| `TOP_K` | `4` | Chunks sent to the LLM |
| `SEARCH_TYPE` | `similarity` | `mmr` diversifies results |
| `MIN_RELEVANCE` | `0.0` | Cut-off (0-1) below which chunks are dropped; if nothing passes, the bot refuses without calling the LLM |
| `MAX_HISTORY_TURNS` | `3` | Turns used for follow-up resolution |

## Evaluation

```bash
pip install -r requirements-eval.txt
python evaluate.py --judge-provider groq           # retrieval metrics + RAGAS faithfulness & answer relevancy
python evaluate.py --full                          # + context precision / recall
python evaluate.py --no-ragas                      # retrieval metrics only, no judge LLM
```

`eval/qa_pairs.json` holds **14 answerable questions with ground-truth answers and expected source files, plus 2 out-of-scope questions** the bot must refuse. A Markdown/JSON report with per-question detail is written to `eval/results/`.

| Metric | What it tells you |
|---|---|
| `hit_rate@k`, `mrr`, `context_precision@k` | Did retrieval surface the right *source file*? (cheap, no LLM) |
| `abstention_accuracy` | Does the bot refuse the out-of-scope questions? |
| RAGAS `faithfulness` | Is every claim in the answer supported by the retrieved context? (hallucination check) |
| RAGAS `answer_relevancy` | Does the answer address the question? |
| RAGAS `llm_context_precision/recall` (`--full`) | Are retrieved chunks relevant / complete vs. the ground truth? |

Tips: use a strong judge (Groq 70B, GPT-4o, Gemini) - small local judges often emit malformed JSON that RAGAS scores as `NaN`. The RAGAS code targets the `ragas>=0.2` API; if a newer release renames imports, adjust `run_ragas()` in `rag_chatbot/evaluation.py`. Free-tier rate limits can make RAGAS runs slow; use `--limit 5` to try it first.

Please record your own scores for your chosen backend in the table below after running:

| Run | LLM | Embeddings | Faithfulness | Answer relevancy | Hit-rate@4 |
|---|---|---|---|---|---|
| _fill in_ | | | | | |

## Testing

```bash
pip install -r requirements-dev.txt
make test        # or: LLM_PROVIDER=fake EMBEDDING_PROVIDER=fake python -m pytest -q
```
The 11 tests exercise loaders (md/pdf/csv), chunking, ingestion idempotency, retrieval, streaming, history rewriting, abstention, FAISS, config validation, and the evaluation harness - all offline.

## Docker

```bash
cp .env.example .env
docker compose up --build        # UI on http://localhost:8501 (+ an Ollama container)
docker compose exec ollama ollama pull llama3.1:8b
```
Using a hosted LLM instead? Set `LLM_PROVIDER` and the API key in `.env` and remove the `ollama` service from `docker-compose.yml`.

## Project structure

```
rag-chatbot/
├── app.py                  Streamlit chat UI
├── cli.py                  Terminal chat
├── ingest.py               Build / extend the vector index
├── evaluate.py             Retrieval metrics + RAGAS
├── rag_chatbot/
│   ├── config.py           Settings (env-driven, validated)
│   ├── loaders.py          PDF / MD / TXT / CSV / URL ingestion
│   ├── chunking.py         Overlapping, structure-aware splitting
│   ├── embeddings.py       Embedding factory (+ offline hashing model)
│   ├── vectorstore.py      Chroma / FAISS build, load, manifest
│   ├── ingestion.py        load → chunk → embed → index orchestration
│   ├── pipeline.py         Retrieval, prompt assembly, streaming generation
│   ├── prompts.py          Grounding + query-rewrite prompts
│   ├── llm.py              LLM factory (+ offline stand-in)
│   └── evaluation.py       Metrics and report writer
├── data/raw/               Sample knowledge base (7 Markdown + 1 PDF + 1 CSV)
├── eval/qa_pairs.json      Evaluation set
├── docs/                   Problem domain write-up, architecture
├── tests/                  Offline pytest suite
└── tools/make_sample_pdf.py
```

More detail: [docs/problem_domain.md](docs/problem_domain.md) · [docs/architecture.md](docs/architecture.md)

## Troubleshooting

| Symptom | Fix |
|---|---|
| `No chroma index found ...` | Run `python ingest.py` (or **Rebuild all** in the sidebar) |
| `The index was built with embeddings X but ...` | You changed the embedding model; run `python ingest.py --rebuild` |
| `Connection refused` on port 11434 | Start Ollama (`ollama serve`) and `ollama pull llama3.1:8b` |
| `Environment variable GROQ_API_KEY is not set` | Add the key to `.env` |
| Answers say "I don't have enough information" too often | Raise `TOP_K`, lower `MIN_RELEVANCE`, or check the source is actually indexed (sidebar shows file count) |
| Answers wander off-document | Lower `LLM_TEMPERATURE`, use a larger model, raise `MIN_RELEVANCE` to ~0.3 |
| Slow first start | The embedding model downloads once; later runs use the cache |

## Limitations and next steps

- Chunk sizes are approximate tokens; for exact budgets plug in a tokenizer-based length function in `chunking.py`.
- Add a cross-encoder re-ranker or hybrid (BM25 + vector) retrieval for larger corpora.
- Add authentication and per-user document scopes before exposing the app publicly.
- Scanned PDFs need OCR before ingestion.

## References

[RAG paper (Lewis et al., 2020)](https://arxiv.org/abs/2005.11401) · [LangChain RAG tutorial](https://python.langchain.com/docs/tutorials/rag/) · [ChromaDB](https://docs.trychroma.com/getting-started) · [Ollama](https://github.com/ollama/ollama) · [RAGAS](https://github.com/explodinggradients/ragas)

## License

MIT

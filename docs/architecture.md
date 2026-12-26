# Architecture

![Architecture diagram](architecture.svg)

```mermaid
flowchart LR
  subgraph Ingestion["Offline - python ingest.py"]
    S[PDF / MD / TXT / CSV / URLs] --> L[Loaders]
    L --> C["Chunker<br/>200 tok / 40 overlap"]
    C --> E[Embedding model]
    E --> V[(Vector store<br/>Chroma / FAISS)]
  end
  subgraph Query["Online - Streamlit / CLI"]
    Q[User question + history] --> R[Query rewrite]
    R --> RT[Retriever top-k]
    RT <--> V
    RT --> P[Prompt builder]
    P --> LLM[LLM backend]
    LLM --> A[Grounded answer + citations]
  end
```

## Module map

| Module | Responsibility | Pipeline step |
|---|---|---|
| `rag_chatbot/loaders.py` | Read PDF/MD/TXT/CSV/URLs, normalise metadata (`source`, `page`, `title`) | 1 |
| `rag_chatbot/chunking.py` | Structure-aware overlapping splits, deterministic `chunk_id` | 2 |
| `rag_chatbot/embeddings.py` | Embedding factory (HuggingFace, Ollama, OpenAI, offline hashing) | 3 |
| `rag_chatbot/vectorstore.py` | Build/load Chroma or FAISS, `manifest.json`, compatibility check | 4 |
| `rag_chatbot/pipeline.py` | Query rewrite, retrieval, context formatting, streaming generation | 5-7 |
| `rag_chatbot/prompts.py` | Grounding rules, citation format, injection guard | 6 |
| `rag_chatbot/llm.py` | LLM factory (Ollama, Groq, OpenAI, Gemini, offline demo) | 7 |
| `app.py` / `cli.py` | Streamlit UI / terminal UI | 8 |
| `rag_chatbot/evaluation.py` | Retrieval metrics + RAGAS | evaluation |
| `run.py` / `doctor.py` | One-command launcher (opens the browser) / setup checker | tooling |

## Design decisions

- **LCEL only.** The pipeline uses `prompt | llm | parser` from `langchain-core`, not the legacy `langchain.chains` helpers, so it is not tied to a single LangChain release line.
- **Two-phase API (`prepare` -> `generate_stream`).** Retrieval finishes before generation starts, so the UI can stream tokens and still show sources, and the evaluator can capture the exact contexts the LLM saw.
- **Deterministic chunk IDs.** `sha1(source, page, row, offset, text)` makes `ingest.py` idempotent: re-running upserts instead of duplicating.
- **Manifest guard.** The embedding model used to build the index is stored in `manifest.json`; loading with a different model fails with a clear message rather than returning garbage or a dimension error.
- **Abstention by design.** The prompt demands a fixed refusal sentence when the context lacks the answer, and `MIN_RELEVANCE` adds a retrieval-level cut-off. `evaluate.py` measures abstention accuracy on out-of-scope questions.
- **Prompt-injection hygiene.** Retrieved text is delimited in `<context>` tags and declared untrusted in the system prompt.
- **Token sizes are approximate** (1 token ~ 4 characters) to avoid a tokenizer download; adjust `CHUNK_SIZE` if you need exact token budgets.

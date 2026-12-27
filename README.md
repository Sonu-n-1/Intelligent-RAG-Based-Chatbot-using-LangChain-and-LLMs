# Intelligent RAG Chatbot (LangChain + LLMs)

A **Retrieval-Augmented Generation (RAG)** chatbot that answers questions from *your own documents* instead of guessing. It reads PDFs, Markdown/TXT files, CSVs and web pages, stores them in a vector database, finds the passages relevant to each question, and has an LLM write an answer **with citations** - or say it doesn't know.

The bundled demo knowledge base is a fictional college's policies (attendance, library, hostel, fees, placements). Replace it with your own documents to reuse the project.

![Architecture](docs/architecture.svg)

## Features

- Complete 8-step RAG pipeline: load → chunk → embed → index → retrieve → augment → generate → UI
- Switchable backends via `.env`: LLM (**Groq**, **Ollama**, **OpenAI**, **Gemini**), embeddings (sentence-transformers, Ollama/Nomic, OpenAI), vector store (**ChromaDB**, **FAISS**)
- Grounded answers with `[1]`-style citations, source file/page and relevance scores; refuses when the documents don't contain the answer
- Follow-up questions work ("and for lost books?") through query rewriting
- Streamlit chat UI with streaming, document upload and a CLI
- Evaluation with **RAGAS** (faithfulness, answer relevancy) plus retrieval metrics
- `doctor.py` setup checker, `run.py` one-command launcher, 18 offline tests, CI and Docker

---

# Step-by-step: run it on your computer

Follow the steps in order. Commands marked **Windows** are for PowerShell (the VS Code terminal); **Mac/Linux** commands are given where they differ.

## Step 1 - Install the tools

| Tool | Version | Notes |
|---|---|---|
| **Python** | 3.10 - 3.13 (3.12 or 3.13 recommended) | [python.org/downloads](https://www.python.org/downloads/). On the first installer screen **tick "Add python.exe to PATH"**. |
| **VS Code** (optional) | any | [code.visualstudio.com](https://code.visualstudio.com/) with the *Python* extension |
| **Git** (optional) | any | Only needed to clone from GitHub |

**Windows only:** if typing `python` opens the Microsoft Store, turn the shortcut off: *Settings → Apps → Advanced app settings → App execution aliases* → switch **off** `python.exe` and `python3.exe`. Then close and reopen VS Code / your terminal.

Check it worked:
```
python --version
```
It should print `Python 3.12.x` or `3.13.x`. (On Windows, `py --version` also works; if so, use `py` wherever this guide says `python`.)

## Step 2 - Get the project and open the right folder

- **From GitHub:** `git clone https://github.com/Sonu-n-1/Intelligent-RAG-Based-Chatbot-using-LangChain-and-LLMs.git`

In VS Code use **File → Open Folder…** and select the folder that **directly contains `app.py`, `requirements.txt` and `README.md`**.

## Step 3 - Create a virtual environment

**Windows:**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```
If PowerShell says *"running scripts is disabled"*, run `Set-ExecutionPolicy -Scope Process RemoteSigned`, then activate again.

**Mac/Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

## Step 4 - Install the packages
```
pip install -r requirements.txt
```

## Step 5 - Configure your LLM (`.env`)

Create your settings file from the template:

- **Windows:** `copy .env.example .env`
- **Mac/Linux:** `cp .env.example .env`

Open `.env` in VS Code and choose **one** option:

### Option A - Groq (free, fastest to set up, recommended)
1. Go to [console.groq.com](https://console.groq.com), sign up, open **API Keys → Create API Key**, copy the key.
2. In `.env` change these two lines (no quotes, no spaces around `=`):
   ```
   LLM_PROVIDER=groq
   GROQ_API_KEY=gsk_your_key_here
   ```
3. Leave `LLM_MODEL=` empty to use the default (`openai/gpt-oss-20b`). Model names change over time; if you ever see *model not found*, see [Troubleshooting](#troubleshooting).

### Option B - Ollama (free, runs on your PC; needs ~8 GB RAM)
1. Install [Ollama](https://ollama.com) and start it.
2. Run `ollama pull llama3.1:8b` (about 5 GB).
3. Keep `LLM_PROVIDER=ollama` (the default). Nothing else to change.

### Option C - Google Gemini or OpenAI
Set `LLM_PROVIDER=gemini` + `GOOGLE_API_KEY=...`, or `LLM_PROVIDER=openai` + `OPENAI_API_KEY=...`.

**Save the file with `Ctrl+S`.** Never share or commit your key (`.env` is already in `.gitignore`).

## Step 6 - Check your setup
```
python ingest.py
python doctor.py --test-llm
```
Each line is marked `[ OK ]`, `[WARN]` or `[FAIL]`, with the fix printed underneath. It verifies Python, packages, `.env`, your API key and sends one tiny test request to your LLM. Fix any `[FAIL]` before continuing.
## Step 7 - Start the chatbot
```
python run.py
```
Your **browser opens automatically** at **http://localhost:8501**. 

- **Browser didn't open?** Open any browser and type `http://localhost:8501` yourself, or `Ctrl+Click` the link in the terminal.
- Prefer the raw command? `streamlit run app.py` works too. If it asks for an **Email**, just press **Enter**.

## Step 8 - Ask questions
Click an example question in the sidebar, or type your own:

- *What is the minimum attendance needed for the end-semester exam?*
- *How much is the library fine for a late book?*
- *Who qualifies for the need-based scholarship?*
- *Who won the 2011 cricket world cup?* → the bot should say it doesn't have the information.

Open **📚 Sources** under an answer to see which files and passages were used.

## Step 9 - Stop the app
Click the terminal and press **`Ctrl+C`**. Closing the browser tab does **not** stop it.

## Next time you want to use it
```
# 1. open the project folder in VS Code, open a terminal
.venv\Scripts\Activate.ps1      # Windows   (Mac/Linux: source .venv/bin/activate)
python run.py
```
No need to reinstall or re-ingest unless you changed packages or documents.

---

## Use your own documents
1. Delete the sample files in `data/raw/` and copy in your own `.pdf`, `.md`, `.txt` or `.csv` files (sub-folders are fine). You can also add web pages, one URL per line, in `data/urls.txt`.
2. In `.env` set `ASSISTANT_NAME` and `KNOWLEDGE_DOMAIN` so the prompt describes your domain.
3. Rebuild: `python ingest.py --rebuild`

You can also add files from the app's sidebar (**Add documents → Add files**). If you change the *embedding model*, always rebuild; the app refuses to mix them and tells you so.

## Other ways to chat
```
python cli.py                                   # terminal chat (/sources /clear /quit)
python cli.py --ask "What is the library fine?" --show-sources
python ingest.py --vector-store faiss           # use FAISS instead of ChromaDB
python ingest.py --embedding-provider ollama    # Nomic embeddings (after `ollama pull nomic-embed-text`)
```

## Evaluation (accuracy scores)

Note: Groq's free tier has a daily request limit (100 per day on the account used here). A full run without `--full` needs roughly 60 requests; `--full` may exceed the limit.

**1. Install the evaluation package (once):**
```
pip install -r requirements-eval.txt
```
Without this step `evaluate.py` prints *"RAGAS skipped: RAGAS is not installed"* and only the retrieval metrics.

**2. Run it:**
```
python evaluate.py --no-ragas                   # quick: retrieval metrics only, no judge LLM
python evaluate.py --limit 3 --delay 5          # try RAGAS on 3 questions first
python evaluate.py --delay 5                    # full run on all 16 questions
python evaluate.py --delay 5 --full             # also context precision / recall
```
`eval/qa_pairs.json` has **14 answerable questions with ground truth + 2 out-of-scope questions** the bot must refuse. Results print in the terminal and a detailed per-question report is saved in `eval/results/`.

> **Slow, with "Retrying request ... in 9 seconds" lines?** That is the free API tier's rate limit, not an error. The client waits and retries automatically. `--delay 5` spaces the questions out, and `--workers 1` makes the RAGAS judge calls gentler still. A full RAGAS run can take 10+ minutes on a free tier; let it finish.

| Metric | Meaning |
|---|---|
| `hit_rate@k` | Share of questions where at least one retrieved chunk came from the correct source file (this is your **Hit-rate@4** when `TOP_K=4`) |
| `mrr` | How high the correct file ranks (1.0 = always first) |
| `context_precision@k (source-level)` | Share of the retrieved chunks that came from the correct file. Low values are normal with a small knowledge base: only 1-2 files are "correct" but 4 chunks are always returned |
| `abstention_accuracy` | Does the bot refuse the out-of-scope questions? |
| RAGAS `faithfulness` | Is every claim supported by the retrieved context (no hallucination)? |
| RAGAS `answer_relevancy` | Does the answer address the question? |

The judge is your `.env` LLM by default; override it with `--judge-provider groq --judge-model <name>`. Small local judges often produce malformed output that RAGAS scores as `NaN` (shown as `null`). Scores vary slightly between runs because LLMs are not fully deterministic.

Record your own results here after running:

| Run | LLM | Embeddings | Faithfulness | Answer relevancy | Hit-rate@4 |
|---|---|---|---|---|---|
| 200-token chunks | groq: openai/gpt-oss-20b | huggingface: all-MiniLM-L6-v2 | 0.962 | 0.912 | 1.0 |

Measured on 16 questions (14 answerable, 2 out of scope). Both out-of-scope questions were refused. The test set is small, so treat these scores as a sanity check.

## Tests
```
pip install -r requirements-dev.txt
```
- **Windows:** `$env:LLM_PROVIDER="fake"; $env:EMBEDDING_PROVIDER="fake"; python -m pytest -q`
- **Mac/Linux:** `make test`

The 18 tests run fully offline (loaders, chunking, idempotent ingestion, retrieval, streaming, history, abstention, FAISS, config validation, evaluation harness, reasoning-tag stripping, error messages). `fake` mode uses lexical stand-ins for the embedding model and LLM; it checks the wiring only and its answers are **not** representative.

## Docker (optional)
```
cp .env.example .env
docker compose up --build            # UI on http://localhost:8501 (+ an Ollama container)
docker compose exec ollama ollama pull llama3.1:8b
```
Using Groq/OpenAI/Gemini instead? Set the provider and key in `.env` and delete the `ollama` service from `docker-compose.yml`.

## Configuration reference
All settings live in `.env` (see `.env.example` for comments).

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` / `LLM_MODEL` | `ollama` / provider default | Generation backend and model |
| `LLM_TEMPERATURE` | `0.1` | Keep low for factual Q&A |
| `EMBEDDING_PROVIDER` / `EMBEDDING_MODEL` | `huggingface` / MiniLM | Embedding backend and model |
| `VECTOR_STORE` | `chroma` | `chroma` or `faiss`; re-ingesting replaces edited files. After deleting a file, use `--rebuild` |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `200` / `40` | Tokens (approximated as 4 characters each) |
| `TOP_K` | `4` | Chunks sent to the LLM |
| `SEARCH_TYPE` | `similarity` | `mmr` diversifies results |
| `MIN_RELEVANCE` | `0.0` | Drop chunks scoring below this (0-1). If none pass, the bot refuses without calling the LLM |
| `MAX_HISTORY_TURNS` | `3` | Turns used to resolve follow-up questions |

## Project structure
```
rag-chatbot/
├── run.py                  One-command launcher (index if needed → start app → open browser)
├── doctor.py               Setup checker with fixes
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
│   ├── ingestion.py        load → chunk → embed → index
│   ├── pipeline.py         Retrieval, prompts, streaming generation, error hints
│   ├── prompts.py          Grounding + query-rewrite prompts
│   ├── llm.py              LLM factory (+ offline stand-in)
│   └── evaluation.py       Metrics and report writer
├── data/raw/               Sample knowledge base (6 Markdown + 1 PDF + 1 CSV)
├── eval/qa_pairs.json      Evaluation set
├── docs/                   Problem-domain write-up, architecture
├── tests/                  Offline pytest suite
└── .streamlit/config.toml  UI settings (browser auto-open is ON)
```
More: [docs/problem_domain.md](docs/problem_domain.md) · [docs/architecture.md](docs/architecture.md)

---

## Troubleshooting

Run `python doctor.py` first; it detects most of these and prints the fix.

| Symptom | Fix |
|---|---|
| **Browser doesn't open** | Start with `python run.py`, or open `http://localhost:8501` manually. Make sure `.streamlit/config.toml` does not contain `headless = true`. |
| Terminal stops at **"Email:"** | Press **Enter** (leave it blank). `ingest.py` and `run.py` normally prevent this prompt. |
| `python` is not recognized / opens Microsoft Store | Reinstall Python with *Add to PATH* ticked, turn off the Store aliases (Step 1), reopen the terminal. |
| `Activate.ps1 ... running scripts is disabled` | `Set-ExecutionPolicy -Scope Process RemoteSigned`, then activate again. |
| `Could not open requirements file` | You're in the wrong folder (often one level too high). `cd` into the folder that contains `requirements.txt` (Step 2). |
| `ModuleNotFoundError` | The venv isn't active or Step 4 didn't finish. Activate it and run `pip install -r requirements.txt`. |
| `No chroma index found` | Run `python ingest.py` (or just `python run.py`). |
| `The index was built with embeddings X but ...` | You changed the embedding model. Run `python ingest.py --rebuild`. |
| **`model_not_found` / "model does not exist"** | Provider renamed or removed the model. Run `python doctor.py --list-groq-models`, copy a chat-model name into `.env` as `LLM_MODEL=<name>`, restart the app. |
| `API key was rejected` / `GROQ_API_KEY is not set` | Re-copy the key into `.env` (no quotes/spaces), save with Ctrl+S, restart. |
| `Rate limit reached` (429) | Free-tier limit; wait a minute and retry. |
| `Connection refused` on port 11434 | Start Ollama and run `ollama pull llama3.1:8b`. |
| `Port 8501 is already in use` | Stop the old app (`Ctrl+C`) or use `python run.py --port 8600`. |
| Answers say "I don't have enough information" too often | Raise `TOP_K`, lower `MIN_RELEVANCE`, check the file really is indexed (sidebar shows the file count). |
| `HF_TOKEN` / "unauthenticated requests" notice | Harmless, ignore it. |
| Install fails on a package with Python 3.14+ | Use Python 3.12 or 3.13. |

## Limitations and next steps
- Chunk sizes are approximate tokens (1 token ≈ 4 characters).
- For larger corpora add a re-ranker or hybrid (BM25 + vector) retrieval.
- Add authentication and per-user document scopes before exposing the app publicly.
- Scanned PDFs need OCR before ingestion.

## References
[RAG paper (Lewis et al., 2020)](https://arxiv.org/abs/2005.11401) · [LangChain RAG tutorial](https://python.langchain.com/docs/tutorials/rag/) · [ChromaDB](https://docs.trychroma.com/getting-started) · [Ollama](https://github.com/ollama/ollama) · [RAGAS](https://github.com/explodinggradients/ragas) · [Groq models](https://console.groq.com/docs/models)

## License
MIT

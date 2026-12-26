#!/usr/bin/env python
"""Setup checker - run this first if anything misbehaves.

    python doctor.py                     # check Python, packages, .env, API key, index
    python doctor.py --test-llm          # also send one tiny request to your LLM
    python doctor.py --list-groq-models  # show the model names your Groq key can use
"""
import argparse
import importlib
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
results = []


def report(level: str, title: str, fix: str = "") -> None:
    results.append(level)
    print(f"[{level:^4}] {title}")
    if fix:
        for line in fix.splitlines():
            print(f"         -> {line}")


def check_python() -> None:
    v = sys.version_info
    label = f"Python {v.major}.{v.minor}.{v.micro}"
    if v < (3, 10):
        report("FAIL", label, "Install Python 3.11-3.13 from python.org (tick 'Add python.exe to PATH').")
    elif v >= (3, 14):
        report("WARN", label, "Very new: some libraries may not support it yet. Python 3.12 or 3.13 is safest.")
    else:
        report("OK", label)
    if sys.prefix == sys.base_prefix:
        report("WARN", "Virtual environment is not active",
               "Windows: .venv\\Scripts\\Activate.ps1   |   Mac/Linux: source .venv/bin/activate")
    else:
        report("OK", "Virtual environment active")


def check_packages(embedding_provider: str, llm_provider: str) -> bool:
    needed = {"dotenv": "python-dotenv", "langchain_core": "langchain-core",
              "langchain_community": "langchain-community", "langchain_text_splitters": "langchain-text-splitters",
              "langchain_chroma": "langchain-chroma", "chromadb": "chromadb", "pypdf": "pypdf",
              "streamlit": "streamlit"}
    if embedding_provider == "huggingface":
        needed.update({"langchain_huggingface": "langchain-huggingface", "sentence_transformers": "sentence-transformers"})
    needed.update({"ollama": {"langchain_ollama": "langchain-ollama"}, "groq": {"langchain_groq": "langchain-groq"},
                   "openai": {"langchain_openai": "langchain-openai"},
                   "gemini": {"langchain_google_genai": "langchain-google-genai"}}.get(llm_provider, {}))
    missing = []
    for mod, pip_name in needed.items():
        try:
            importlib.import_module(mod)
        except Exception:
            missing.append(pip_name)
    if missing:
        report("FAIL", f"Missing packages: {', '.join(missing)}",
               "Run:  pip install -r requirements.txt   (from the folder that contains requirements.txt)")
        return False
    report("OK", "All required packages are installed")
    return True


def groq_models(key: str):
    req = urllib.request.Request("https://api.groq.com/openai/v1/models",
                                 headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=15) as r:
        return sorted(m["id"] for m in json.load(r)["data"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-llm", action="store_true")
    ap.add_argument("--list-groq-models", action="store_true")
    args = ap.parse_args()

    print(f"\nProject folder: {ROOT}\n")
    check_python()

    env_file = ROOT / ".env"
    if env_file.exists():
        report("OK", ".env file found")
    else:
        report("FAIL", ".env file not found",
               "Windows: copy .env.example .env   |   Mac/Linux: cp .env.example .env")

    try:
        from dotenv import load_dotenv
        load_dotenv(env_file)
    except Exception:
        pass
    llm_provider = os.getenv("LLM_PROVIDER", "ollama").lower()
    emb_provider = os.getenv("EMBEDDING_PROVIDER", "huggingface").lower()

    if not check_packages(emb_provider, llm_provider):
        print("\nFix the items above, then run `python doctor.py` again.")
        return 1

    from rag_chatbot.config import Settings
    from rag_chatbot.vectorstore import IndexMismatchError, check_index_compatibility, index_exists, read_manifest

    try:
        s = Settings.from_env().validate()
    except ValueError as exc:
        report("FAIL", f"Invalid configuration: {exc}", "Fix the value in .env")
        return 1
    report("OK", f"LLM: {s.llm_provider}:{s.resolved_llm_model}   Embeddings: {s.embedding_provider}:{s.resolved_embedding_model}")

    key_env = {"groq": "GROQ_API_KEY", "openai": "OPENAI_API_KEY", "gemini": "GOOGLE_API_KEY"}.get(s.llm_provider)
    if key_env:
        key = os.getenv(key_env, "")
        if not key:
            report("FAIL", f"{key_env} is empty", f"Open .env, add {key_env}=your_key (no quotes/spaces), save with Ctrl+S.")
        elif any(w in key.lower() for w in ("your_key", "paste", "xxxx", "here")):
            report("FAIL", f"{key_env} still contains a placeholder", "Replace it with your real key.")
        else:
            report("OK", f"{key_env} is set ({key[:4]}...)")
    elif s.llm_provider == "ollama":
        try:
            with urllib.request.urlopen(s.ollama_base_url + "/api/tags", timeout=3) as r:
                names = [m["name"] for m in json.load(r).get("models", [])]
            if any(n == s.resolved_llm_model or n.split(":")[0] == s.resolved_llm_model.split(":")[0] for n in names):
                report("OK", f"Ollama is running and has '{s.resolved_llm_model}'")
            else:
                report("FAIL", f"Ollama is running but '{s.resolved_llm_model}' is not pulled",
                       f"Run:  ollama pull {s.resolved_llm_model}")
        except Exception:
            report("FAIL", "Cannot reach Ollama", "Start the Ollama app (or run `ollama serve`).")

    files = [p for p in s.data_dir.rglob("*") if p.is_file() and not p.name.startswith(".")] if s.data_dir.exists() else []
    report("OK" if files else "FAIL", f"{len(files)} document(s) in {s.data_dir}",
           "" if files else "Put PDF/MD/TXT/CSV files there.")

    if index_exists(s):
        m = read_manifest(s) or {}
        try:
            check_index_compatibility(s)
            report("OK", f"Index found: {m.get('chunk_count', '?')} chunks from {len(m.get('sources', []))} files")
        except IndexMismatchError as exc:
            report("FAIL", "Index was built with a different embedding model", "Run:  python ingest.py --rebuild")
    else:
        report("FAIL", "No index yet", "Run:  python ingest.py")

    if args.list_groq_models:
        key = os.getenv("GROQ_API_KEY", "")
        try:
            print("\nModels available to your Groq key:")
            print("\n".join("  " + m for m in groq_models(key)))
            print("\nCopy one into .env as  LLM_MODEL=<name>  (e.g. an 'openai/gpt-oss-...' or 'llama-...' chat model).")
        except Exception as exc:
            report("FAIL", f"Could not list Groq models: {exc}", "Check GROQ_API_KEY.")

    if args.test_llm:
        try:
            from rag_chatbot.llm import get_chat_model
            from rag_chatbot.pipeline import explain_error, strip_think
            out = get_chat_model(s).invoke("Reply with the single word: OK")
            report("OK", f"LLM replied: {strip_think(str(getattr(out, 'content', out)))[:60]!r}")
        except Exception as exc:
            from rag_chatbot.pipeline import explain_error
            report("FAIL", "LLM request failed", explain_error(exc, s))

    fails = results.count("FAIL")
    print("\n" + ("Everything looks good. Start the app with:  python run.py" if not fails
                  else f"{fails} problem(s) found - fix the items marked FAIL, then run `python doctor.py` again."))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

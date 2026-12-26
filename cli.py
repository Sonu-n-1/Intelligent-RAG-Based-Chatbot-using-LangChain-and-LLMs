#!/usr/bin/env python
"""Command-line chatbot.

    python cli.py                       # interactive chat
    python cli.py --ask "What is the minimum attendance?"
"""
import argparse
import sys

from rag_chatbot.config import Settings
from rag_chatbot.pipeline import RAGPipeline, explain_error
from rag_chatbot.utils import setup_logging
from rag_chatbot.vectorstore import IndexMismatchError, IndexNotFoundError

HELP = "Commands: /sources  show sources of the last answer | /clear  reset history | /quit"


def print_sources(sources) -> None:
    if not sources:
        print("  (no sources retrieved)")
    for s in sources:
        score = f"  relevance={s.score:.2f}" if s.score is not None else ""
        print(f"  [{s.index}] {s.label}{score}\n      {s.snippet}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ask", help="ask one question and exit")
    ap.add_argument("--provider", choices=["ollama", "groq", "openai", "gemini", "fake"])
    ap.add_argument("--model")
    ap.add_argument("--top-k", type=int)
    ap.add_argument("--show-sources", action="store_true", help="always print sources")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    setup_logging("DEBUG" if args.verbose else "WARNING")
    settings = Settings.from_env().with_overrides(
        llm_provider=args.provider, llm_model=args.model, top_k=args.top_k
    )
    try:
        pipeline = RAGPipeline(settings)
    except (IndexNotFoundError, IndexMismatchError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.ask:
        try:
            resp = pipeline.ask(args.ask)
        except Exception as exc:
            print(f"ERROR: {explain_error(exc, settings)}", file=sys.stderr)
            return 1
        print(resp.answer)
        if args.show_sources:
            print("\nSources:")
            print_sources(resp.sources)
        return 0

    print(f"{settings.assistant_name}  ({settings.describe()['llm']})\n{HELP}\n")
    history, last_sources = [], []
    while True:
        try:
            q = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not q:
            continue
        if q in {"/quit", "/exit"}:
            return 0
        if q == "/clear":
            history, last_sources = [], []
            print("History cleared.")
            continue
        if q == "/sources":
            print_sources(last_sources)
            continue
        try:
            prepared = pipeline.prepare(q, history)
            print("bot > ", end="", flush=True)
            answer = ""
            for token in pipeline.generate_stream(prepared):
                answer += token
                print(token, end="", flush=True)
            print()
        except Exception as exc:
            print(f"\nERROR: {explain_error(exc, settings)}")
            continue
        last_sources = prepared.sources
        if args.show_sources:
            print_sources(last_sources)
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": answer}]


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
"""Evaluate the chatbot on the Q&A set in eval/qa_pairs.json.

    python evaluate.py                    # retrieval metrics + RAGAS faithfulness/relevancy
    python evaluate.py --no-ragas         # retrieval metrics only (no judge LLM needed)
    python evaluate.py --delay 5          # pause 5 s between questions (free-tier rate limits)
    python evaluate.py --full             # also RAGAS context precision / recall
    python evaluate.py --judge-provider groq --judge-model openai/gpt-oss-20b
"""
import argparse
import json
import sys
from pathlib import Path

from rag_chatbot.config import PROJECT_ROOT, Settings
from rag_chatbot.evaluation import load_qa_pairs, retrieval_metrics, run_pipeline, run_ragas, write_report
from rag_chatbot.pipeline import RAGPipeline
from rag_chatbot.utils import setup_logging


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qa", type=Path, default=PROJECT_ROOT / "eval" / "qa_pairs.json")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "eval" / "results")
    ap.add_argument("--no-ragas", action="store_true")
    ap.add_argument("--full", action="store_true", help="add context precision & recall")
    ap.add_argument("--judge-provider", choices=["ollama", "groq", "openai", "gemini"])
    ap.add_argument("--judge-model")
    ap.add_argument("--limit", type=int, help="only run the first N questions")
    ap.add_argument("--delay", type=float, default=0.0, help="seconds to wait between questions (use 5-10 on free API tiers)")
    ap.add_argument("--workers", type=int, default=2, help="parallel RAGAS judge calls (lower = gentler on rate limits)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    setup_logging("DEBUG" if args.verbose else "INFO")
    settings = Settings.from_env().validate()
    pairs = load_qa_pairs(args.qa)[: args.limit]
    pipeline = RAGPipeline(settings)

    rows = run_pipeline(pipeline, pairs, delay=args.delay)
    retrieval = retrieval_metrics(rows)
    ragas = None
    if retrieval["n_failed"]:
        print(f"\nWARNING: {retrieval['n_failed']} question(s) failed, so these results are incomplete. "
              "RAGAS was skipped to save API quota.", file=sys.stderr)
    elif not args.no_ragas:
        try:
            ragas = run_ragas(rows, settings, args.judge_provider, args.judge_model, args.full, args.workers)
        except RuntimeError as exc:
            print(f"\nRAGAS skipped: {exc}", file=sys.stderr)

    report = write_report(args.out_dir, settings, rows, retrieval, ragas)
    print("\n=== Retrieval metrics ===")
    print(json.dumps(retrieval, indent=2))
    if ragas:
        print("\n=== RAGAS (mean) ===")
        print(json.dumps(ragas["summary"], indent=2))
    print(f"\nFull report: {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

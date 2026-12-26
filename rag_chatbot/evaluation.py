"""Evaluation: retrieval metrics (hit-rate, MRR, precision) + RAGAS (faithfulness, relevancy)."""
from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import Settings
from .llm import get_chat_model
from .embeddings import get_embeddings
from .pipeline import RAGPipeline
from .prompts import NO_ANSWER

logger = logging.getLogger(__name__)

_ABSTAIN_MARKERS = ("don't have enough information", "do not have enough information",
                    "not in the knowledge base", "cannot find", "can't find")


def load_qa_pairs(path: Path) -> List[Dict[str, Any]]:
    pairs = json.loads(Path(path).read_text(encoding="utf-8"))
    for p in pairs:
        p.setdefault("answerable", True)
        p.setdefault("expected_sources", [])
    return pairs


def run_pipeline(
    pipeline: RAGPipeline, pairs: List[Dict[str, Any]], delay: float = 0.0
) -> List[Dict[str, Any]]:
    """Answer every question. `delay` (seconds) pauses between questions to respect free-tier rate limits."""
    rows = []
    for i, p in enumerate(pairs, start=1):
        if i > 1 and delay > 0:
            time.sleep(delay)
        logger.info("[%d/%d] %s", i, len(pairs), p["question"])
        try:
            r = pipeline.ask(p["question"])
            answer, sources, latency = r.answer, r.sources, r.latency_s
        except Exception as exc:
            logger.error("Question failed: %s", exc)
            answer, sources, latency = f"ERROR: {exc}", [], 0.0
        rows.append({
            **p,
            "answer": answer,
            "contexts": [s.content for s in sources],
            "retrieved_sources": [s.source for s in sources],
            "latency_s": round(latency, 2),
        })
    return rows


def retrieval_metrics(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    """Source-level retrieval quality for answerable questions + abstention accuracy.

    Questions that failed with an error (e.g. a rate limit) are counted, not scored.
    """
    total = len(rows)
    rows = [r for r in rows if not r["answer"].startswith("ERROR:")]
    answerable = [r for r in rows if r["answerable"] and r["expected_sources"]]
    hits, rr, prec = [], [], []
    for r in answerable:
        expected = set(r["expected_sources"])
        retrieved = r["retrieved_sources"]
        matches = [s in expected for s in retrieved]
        hits.append(1.0 if any(matches) else 0.0)
        first = next((i for i, m in enumerate(matches, start=1) if m), None)
        rr.append(1.0 / first if first else 0.0)
        prec.append(sum(matches) / len(matches) if matches else 0.0)

    unanswerable = [r for r in rows if not r["answerable"]]
    abstained = [
        1.0 if (NO_ANSWER.lower() in r["answer"].lower()
                or any(m in r["answer"].lower() for m in _ABSTAIN_MARKERS)) else 0.0
        for r in unanswerable
    ]

    def mean(xs: List[float]) -> Optional[float]:
        return round(sum(xs) / len(xs), 3) if xs else None

    lat = [r["latency_s"] for r in rows if r["latency_s"]]
    return {
        "n_questions": total,
        "n_failed": total - len(rows),
        "n_answerable": len(answerable),
        "hit_rate@k": mean(hits),
        "mrr": mean(rr),
        "context_precision@k (source-level)": mean(prec),
        "abstention_accuracy": mean(abstained),
        "avg_latency_s": mean(lat),
    }


def run_ragas(
    rows: List[Dict[str, Any]],
    settings: Settings,
    judge_provider: Optional[str] = None,
    judge_model: Optional[str] = None,
    full: bool = False,
    workers: int = 2,
) -> Dict[str, Any]:
    """Score answerable questions with RAGAS. Returns {"summary": {...}, "per_question": [...]}.

    Targets the ragas>=0.2 API. The judge LLM should be a capable model; small local models
    often produce malformed JSON and yield NaN scores.
    """
    try:
        from ragas import EvaluationDataset, evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import Faithfulness, ResponseRelevancy
        from ragas.run_config import RunConfig
    except ImportError as exc:
        raise RuntimeError("RAGAS is not installed. Run:  pip install -r requirements-eval.txt") from exc

    judge_settings = settings.with_overrides(llm_provider=judge_provider, llm_model=judge_model)
    if judge_settings.llm_provider == "fake":
        raise RuntimeError("RAGAS needs a real LLM judge; set LLM_PROVIDER or --judge-provider.")

    # strictness=1: ask the judge for one completion per call (Groq rejects n > 1).
    metrics = [Faithfulness(), ResponseRelevancy(strictness=1)]
    if full:
        from ragas.metrics import LLMContextPrecisionWithReference, LLMContextRecall
        metrics += [LLMContextPrecisionWithReference(), LLMContextRecall()]

    scored_rows = [r for r in rows if r["answerable"] and r["contexts"] and not r["answer"].startswith("ERROR")]
    dataset = EvaluationDataset.from_list([
        {
            "user_input": r["question"],
            "retrieved_contexts": r["contexts"],
            "response": r["answer"],
            "reference": r["ground_truth"],
        }
        for r in scored_rows
    ])
    result = evaluate(
        dataset,
        metrics=metrics,
        llm=LangchainLLMWrapper(get_chat_model(judge_settings)),
        embeddings=LangchainEmbeddingsWrapper(get_embeddings(settings)),
        # RAGAS defaults to 16 parallel calls, which free-tier APIs reject; go gently and retry patiently.
        run_config=RunConfig(max_workers=workers, timeout=300, max_retries=10, max_wait=90),
    )
    df = result.to_pandas()
    numeric = df.select_dtypes("number")
    def _clean(x: float) -> Optional[float]:
        return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), 3)

    summary = {col: _clean(numeric[col].mean()) for col in numeric.columns}
    per_question = []
    for r, (_, score_row) in zip(scored_rows, df.iterrows()):
        per_question.append({
            "question": r["question"],
            **{c: _clean(score_row[c]) for c in numeric.columns},
        })
    return {"summary": summary, "per_question": per_question}


def write_report(
    out_dir: Path,
    settings: Settings,
    rows: List[Dict[str, Any]],
    retrieval: Dict[str, Any],
    ragas: Optional[Dict[str, Any]],
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    (out_dir / f"results_{stamp}.json").write_text(
        json.dumps({"config": settings.describe(), "retrieval": retrieval,
                    "ragas": ragas, "rows": rows}, indent=2, default=str),
        encoding="utf-8",
    )

    lines = [f"# RAG evaluation report ({stamp})", "", "## Configuration"]
    lines += [f"- **{k}**: {v}" for k, v in settings.describe().items()]
    lines += ["", "## Retrieval metrics", "", "| Metric | Value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in retrieval.items()]
    if ragas:
        lines += ["", "## RAGAS metrics (mean over answerable questions)", "", "| Metric | Score |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in ragas["summary"].items()]
    lines += ["", "## Per-question results", ""]
    for i, r in enumerate(rows, start=1):
        lines += [
            f"### {i}. {r['question']}",
            f"- **Expected**: {r.get('ground_truth', '(not answerable from the knowledge base)')}",
            f"- **Answer**: {r['answer']}",
            f"- **Retrieved from**: {', '.join(dict.fromkeys(r['retrieved_sources'])) or '-'}",
            "",
        ]
    path = out_dir / f"report_{stamp}.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path

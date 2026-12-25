from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Literal

from app.generator import synthesize_answer
from app.retriever import HybridRetriever
from app.schemas import EvalCaseResult, EvalReport


def run_benchmark(
    retriever: HybridRetriever,
    benchmark_path: Path,
    mode: Literal["hybrid", "dense", "bm25"] = "hybrid",
    chunk_size: int = 520,
    chunk_overlap: int = 90,
    min_confidence: float = 0.16,
) -> EvalReport:
    cases = json.loads(benchmark_path.read_text(encoding="utf-8"))
    results: list[EvalCaseResult] = []

    answerable_count = 0
    unanswerable_count = 0
    hits_at_1 = 0
    hits_at_3 = 0
    rr_sum = 0.0
    abstention_correct_count = 0
    grounding_sum = 0.0
    latency_sum = 0.0

    for case in cases:
        t0 = time.perf_counter()
        hits, confidence, _ = retriever.retrieve(
            query=case["question"],
            top_k=5,
            mode=mode,
        )
        _, abstained, _, grounding, _, _ = synthesize_answer(
            query=case["question"],
            hits=hits,
            confidence=confidence,
            min_confidence=min_confidence,
            provider="local",
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        latency_sum += elapsed_ms
        grounding_sum += grounding

        should_abstain = bool(case.get("should_abstain", False))
        expected_doc = case.get("expected_doc")
        expected_keywords = [k.lower() for k in case.get("expected_keywords", [])]
        top_doc = hits[0].filename if hits else None

        hit1 = False
        hit3 = False
        rr = 0.0

        if should_abstain:
            unanswerable_count += 1
            abstention_ok = abstained is True
        else:
            answerable_count += 1
            abstention_ok = abstained is False
            for idx, h in enumerate(hits, start=1):
                doc_match = (expected_doc is None) or (h.filename == expected_doc)
                kw_match = (not expected_keywords) or any(kw in h.text.lower() for kw in expected_keywords)
                if doc_match and kw_match:
                    rr = 1.0 / idx
                    if idx == 1:
                        hit1 = True
                    if idx <= 3:
                        hit3 = True
                    break
            hits_at_1 += int(hit1)
            hits_at_3 += int(hit3)
            rr_sum += rr

        if abstention_ok:
            abstention_correct_count += 1

        results.append(
            EvalCaseResult(
                case_id=case["id"],
                question=case["question"],
                expected_doc=expected_doc,
                should_abstain=should_abstain,
                abstained=abstained,
                top_doc=top_doc,
                hit_at_1=hit1,
                hit_at_3=hit3,
                reciprocal_rank=round(rr, 4),
                abstention_correct=abstention_ok,
                grounding_score=grounding,
                latency_ms=elapsed_ms,
            )
        )

    total = len(results)
    return EvalReport(
        mode=mode,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        total_cases=total,
        answerable_cases=answerable_count,
        unanswerable_cases=unanswerable_count,
        recall_at_1=round(hits_at_1 / max(1, answerable_count), 4),
        recall_at_3=round(hits_at_3 / max(1, answerable_count), 4),
        mrr=round(rr_sum / max(1, answerable_count), 4),
        abstention_accuracy=round(abstention_correct_count / max(1, total), 4),
        avg_grounding_score=round(grounding_sum / max(1, total), 4),
        avg_latency_ms=round(latency_sum / max(1, total), 2),
        results=results,
    )

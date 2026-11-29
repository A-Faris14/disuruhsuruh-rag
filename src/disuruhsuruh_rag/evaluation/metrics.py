"""Retrieval metrics calculation engine."""

from __future__ import annotations

from typing import List, Sequence
from disuruhsuruh_rag.evaluation.models import (
    AggregateMetrics,
    OutOfDomainMetrics,
    QueryMetricResult,
    ThresholdAnalysis,
)


def compute_recall_at_k(retrieved_doc_ids: Sequence[str], relevant_faq_ids: Sequence[str], k: int) -> float:
    """Computes Recall@K: fraction of relevant documents retrieved in the top K.

    Recall@K = |Retrieved_K ∩ Relevant| / |Relevant|

    If relevant_faq_ids is empty, returns 0.0.
    """
    if not relevant_faq_ids:
        return 0.0

    retrieved_k = set(retrieved_doc_ids[:k])
    relevant_set = set(relevant_faq_ids)
    hits = len(retrieved_k.intersection(relevant_set))
    return float(hits / len(relevant_set))


def compute_precision_at_k(retrieved_doc_ids: Sequence[str], relevant_faq_ids: Sequence[str], k: int) -> float:
    """Computes Precision@K: fraction of retrieved documents in top K that are relevant.

    Per project requirements: K is always the denominator, even if fewer documents are returned.
    Precision@K = |Retrieved_K ∩ Relevant| / K
    """
    if k <= 0:
        return 0.0

    retrieved_k = set(retrieved_doc_ids[:k])
    relevant_set = set(relevant_faq_ids)
    hits = len(retrieved_k.intersection(relevant_set))
    return float(hits / k)


def compute_mrr_at_k(retrieved_doc_ids: Sequence[str], relevant_faq_ids: Sequence[str], k: int) -> float:
    """Computes Mean Reciprocal Rank (MRR) at K.

    MRR@K = 1 / rank if first relevant document rank <= k, else 0.0.
    Rank is 1-indexed.
    """
    if not relevant_faq_ids or k <= 0:
        return 0.0

    relevant_set = set(relevant_faq_ids)
    for rank, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        if doc_id in relevant_set:
            return 1.0 / rank

    return 0.0


def find_first_relevant_rank(retrieved_doc_ids: Sequence[str], relevant_faq_ids: Sequence[str]) -> int | None:
    """Finds the 1-indexed rank of the first relevant document in the retrieved list."""
    relevant_set = set(relevant_faq_ids)
    for rank, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in relevant_set:
            return rank
    return None


def aggregate_query_metrics(query_results: List[QueryMetricResult]) -> AggregateMetrics:
    """Aggregates retrieval metrics across answerable queries."""
    if not query_results:
        return AggregateMetrics(query_count=0)

    n = len(query_results)
    sum_recall = sum(r.recall_at_k or 0.0 for r in query_results)
    sum_precision = sum(r.precision_at_k or 0.0 for r in query_results)
    sum_mrr = sum(r.mrr_at_k or 0.0 for r in query_results)
    sum_latency = sum(r.latency_ms for r in query_results)

    zero_retrieval = sum(1 for r in query_results if len(r.retrieved_doc_ids) == 0)
    zero_relevant = sum(1 for r in query_results if (r.recall_at_k or 0.0) == 0.0)

    return AggregateMetrics(
        query_count=n,
        mean_recall_at_k=round(sum_recall / n, 4),
        mean_precision_at_k=round(sum_precision / n, 4),
        mean_mrr_at_k=round(sum_mrr / n, 4),
        mean_latency_ms=round(sum_latency / n, 2),
        zero_retrieval_count=zero_retrieval,
        zero_relevant_retrieved_count=zero_relevant,
    )


def compute_out_of_domain_metrics(ood_results: List[QueryMetricResult]) -> OutOfDomainMetrics:
    """Computes retrieval behavior on out-of-domain / unanswerable queries."""
    if not ood_results:
        return OutOfDomainMetrics(query_count=0)

    n = len(ood_results)
    total_docs = sum(len(r.retrieved_doc_ids) for r in ood_results)
    
    max_sims: List[float] = []
    all_sims: List[float] = []
    for r in ood_results:
        if r.retrieved_scores:
            max_sims.append(max(r.retrieved_scores))
            all_sims.extend(r.retrieved_scores)

    mean_max_sim = sum(max_sims) / len(max_sims) if max_sims else 0.0

    return OutOfDomainMetrics(
        query_count=n,
        total_retrieved_docs=total_docs,
        mean_retrieved_docs_per_query=round(total_docs / n, 2),
        mean_max_similarity=round(mean_max_sim, 4),
        similarity_distribution=[round(s, 4) for s in sorted(all_sims, reverse=True)],
    )


def evaluate_similarity_thresholds(
    answerable_scores: List[List[float]],
    unanswerable_scores: List[List[float]],
    candidate_thresholds: Sequence[float] = (0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85),
) -> List[ThresholdAnalysis]:
    """Evaluates various candidate similarity thresholds.

    - answerable_pass_rate: fraction of answerable queries where at least one retrieved doc has score >= threshold.
    - unanswerable_suppression_rate: fraction of unanswerable queries where NO retrieved doc has score >= threshold.
    - f1_score: harmonic mean of answerable_pass_rate (sensitivity) and unanswerable_suppression_rate (specificity).
    """
    results: List[ThresholdAnalysis] = []

    ans_count = len(answerable_scores)
    unans_count = len(unanswerable_scores)

    if ans_count == 0 or unans_count == 0:
        return results

    for th in candidate_thresholds:
        # Answerable passes if top score >= th
        ans_passed = sum(1 for scores in answerable_scores if any(s >= th for s in scores))
        ans_pass_rate = ans_passed / ans_count

        # Unanswerable suppressed if NO score >= th (i.e. max score < th)
        unans_suppressed = sum(1 for scores in unanswerable_scores if not any(s >= th for s in scores))
        unans_suppression_rate = unans_suppressed / unans_count

        if (ans_pass_rate + unans_suppression_rate) > 0:
            f1 = 2 * (ans_pass_rate * unans_suppression_rate) / (ans_pass_rate + unans_suppression_rate)
        else:
            f1 = 0.0

        results.append(
            ThresholdAnalysis(
                threshold=round(th, 2),
                answerable_pass_rate=round(ans_pass_rate, 4),
                unanswerable_suppression_rate=round(unans_suppression_rate, 4),
                f1_score=round(f1, 4),
            )
        )

    return results

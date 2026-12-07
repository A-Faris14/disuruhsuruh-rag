"""Retrieval benchmark runner and experiment execution."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from disuruhsuruh_rag.config.settings import Settings, get_settings
from disuruhsuruh_rag.embeddings.base import BaseEmbeddingProvider
from disuruhsuruh_rag.embeddings.factory import create_embedding_provider
from disuruhsuruh_rag.evaluation.loader import load_evaluation_dataset
from disuruhsuruh_rag.evaluation.models import (
    AggregateMetrics,
    EvaluationDataset,
    EvaluationQuery,
    OutOfDomainMetrics,
    ProviderBenchmarkResult,
    QueryMetricResult,
    ThresholdAnalysis,
)
from disuruhsuruh_rag.evaluation.metrics import (
    aggregate_query_metrics,
    compute_mrr_at_k,
    compute_out_of_domain_metrics,
    compute_precision_at_k,
    compute_recall_at_k,
    evaluate_similarity_thresholds,
    find_first_relevant_rank,
)
from disuruhsuruh_rag.indexing.pipeline import index_knowledge_base
from disuruhsuruh_rag.retrieval.engine import RetrievalEngine
from disuruhsuruh_rag.vector_store.collection import generate_collection_name
from disuruhsuruh_rag.vector_store.factory import create_vector_store

logger = logging.getLogger(__name__)


class RetrievalBenchmarkRunner:
    """Orchestrates retrieval benchmark experiments over evaluation datasets and embedding providers."""

    def __init__(
        self,
        dataset: EvaluationDataset,
        settings: Optional[Settings] = None,
        top_k_candidates: Sequence[int] = (1, 3, 5),
    ) -> None:
        self.dataset = dataset
        self.settings = settings or get_settings()
        self.top_k_candidates = sorted(list(top_k_candidates))

    def evaluate_retrieval_engine(
        self,
        retrieval_engine: RetrievalEngine,
        provider_name: str,
        model_name: str,
        dimensions: Optional[int] = None,
        collection_name: str = "",
    ) -> ProviderBenchmarkResult:
        """Runs evaluation queries across all K candidates against a configured retrieval engine."""
        max_k = max(self.top_k_candidates)

        raw_query_records: List[Dict] = []
        for q in self.dataset.queries:
            t0 = time.perf_counter()
            ret_resp = retrieval_engine.retrieve(query=q.query, top_k=max_k)
            latency_ms = (time.perf_counter() - t0) * 1000.0

            doc_ids = [doc.id for doc in ret_resp.documents]
            sim_scores = [doc.similarity for doc in ret_resp.documents]

            raw_query_records.append({
                "query": q,
                "retrieved_doc_ids": doc_ids,
                "retrieved_scores": sim_scores,
                "latency_ms": latency_ms,
            })

        # Calculate per-K metrics for answerable queries
        per_k_metrics: Dict[int, AggregateMetrics] = {}
        query_details: List[QueryMetricResult] = []

        answerable_scores: List[List[float]] = []
        unanswerable_scores: List[List[float]] = []

        for k in self.top_k_candidates:
            k_answerable_results: List[QueryMetricResult] = []
            for item in raw_query_records:
                q: EvaluationQuery = item["query"]
                doc_ids = item["retrieved_doc_ids"][:k]
                scores = item["retrieved_scores"][:k]
                is_ans = q.expected_behavior == "answerable"

                if is_ans:
                    recall = compute_recall_at_k(doc_ids, q.relevant_faq_ids, k)
                    precision = compute_precision_at_k(doc_ids, q.relevant_faq_ids, k)
                    mrr = compute_mrr_at_k(doc_ids, q.relevant_faq_ids, k)
                    first_rank = find_first_relevant_rank(doc_ids, q.relevant_faq_ids)
                else:
                    recall = None
                    precision = None
                    mrr = None
                    first_rank = None

                qm = QueryMetricResult(
                    query_id=q.query_id,
                    query_type=q.query_type,
                    is_answerable=is_ans,
                    relevant_faq_ids=q.relevant_faq_ids,
                    retrieved_doc_ids=doc_ids,
                    retrieved_scores=scores,
                    top_k=k,
                    recall_at_k=recall,
                    precision_at_k=precision,
                    mrr_at_k=mrr,
                    first_relevant_rank=first_rank,
                    latency_ms=round(item["latency_ms"], 2),
                )
                if is_ans:
                    k_answerable_results.append(qm)
                if k == 3:  # Keep detail records for production default k=3
                    query_details.append(qm)

            per_k_metrics[k] = aggregate_query_metrics(k_answerable_results)

        # OOD metrics and similarity threshold analysis
        ood_records: List[QueryMetricResult] = []
        for item in raw_query_records:
            q: EvaluationQuery = item["query"]
            scores = item["retrieved_scores"]
            if q.expected_behavior == "answerable":
                answerable_scores.append(scores)
            else:
                unanswerable_scores.append(scores)
                ood_records.append(
                    QueryMetricResult(
                        query_id=q.query_id,
                        query_type=q.query_type,
                        is_answerable=False,
                        relevant_faq_ids=q.relevant_faq_ids,
                        retrieved_doc_ids=item["retrieved_doc_ids"],
                        retrieved_scores=scores,
                        top_k=max_k,
                        latency_ms=round(item["latency_ms"], 2),
                    )
                )

        ood_metrics = compute_out_of_domain_metrics(ood_records)
        th_analysis = evaluate_similarity_thresholds(answerable_scores, unanswerable_scores)

        return ProviderBenchmarkResult(
            provider_name=provider_name,
            model_name=model_name,
            dimensions=dimensions,
            collection_name=collection_name,
            status="completed",
            per_k_metrics=per_k_metrics,
            out_of_domain_metrics=ood_metrics,
            threshold_analysis=th_analysis,
            query_details=query_details,
        )

    def run_provider(
        self,
        provider_name: str,
        model_name: Optional[str] = None,
        dimensions: Optional[int] = None,
    ) -> ProviderBenchmarkResult:
        """Indexes knowledge base if needed and evaluates the provider."""
        try:
            # Create provider using Settings override or direct instantiation
            p_name = provider_name.lower().replace("-", "_")
            if p_name == "gemini":
                from disuruhsuruh_rag.embeddings.providers.gemini import GeminiEmbeddingProvider
                emb_provider = GeminiEmbeddingProvider(
                    api_key=self.settings.gemini_api_key,
                    model_name=model_name or self.settings.gemini_embedding_model,
                    dimensions=dimensions or self.settings.gemini_embedding_dimensions,
                )
            elif p_name == "openai":
                from disuruhsuruh_rag.embeddings.providers.openai import OpenAIEmbeddingProvider
                emb_provider = OpenAIEmbeddingProvider(
                    api_key=self.settings.openai_api_key,
                    model_name=model_name or self.settings.openai_embedding_model,
                    dimensions=dimensions or self.settings.openai_embedding_dimensions,
                )
            elif p_name in ("bge_m3", "bge-m3", "bgem3"):
                from disuruhsuruh_rag.embeddings.providers.bge_m3 import BGEM3EmbeddingProvider
                emb_provider = BGEM3EmbeddingProvider(
                    model_name=model_name or self.settings.bge_m3_model,
                    dimensions=dimensions or self.settings.bge_m3_dimensions,
                    device="cpu",
                )
            else:
                raise ValueError(f"Unsupported embedding provider: {provider_name}")
        except Exception as e:
            logger.warning(f"Skipping provider {provider_name}: {e}")
            return ProviderBenchmarkResult(
                provider_name=provider_name,
                model_name=model_name or "unknown",
                dimensions=dimensions,
                collection_name="",
                status="skipped",
                skip_reason=str(e),
            )

        # Prepare vector store and index if needed
        try:
            vector_store = create_vector_store(settings=self.settings)
            index_knowledge_base(
                settings=self.settings,
                embedding_provider=emb_provider,
                vector_store=vector_store,
                force_reindex=False,
            )
            coll_name = generate_collection_name(
                provider=emb_provider.provider_name,
                model=emb_provider.model_name,
                dimensions=emb_provider.dimensions,
            )
        except Exception as e:
            logger.warning(f"Failed to prepare collection for {provider_name}: {e}")
            return ProviderBenchmarkResult(
                provider_name=provider_name,
                model_name=emb_provider.model_name,
                dimensions=emb_provider.dimensions,
                collection_name="",
                status="skipped",
                skip_reason=f"Indexing/Chroma preparation failed: {e}",
            )

        retrieval_engine = RetrievalEngine(
            settings=self.settings,
            embedding_provider=emb_provider,
            vector_store=vector_store,
        )

        return self.evaluate_retrieval_engine(
            retrieval_engine=retrieval_engine,
            provider_name=provider_name,
            model_name=emb_provider.model_name,
            dimensions=emb_provider.dimensions,
            collection_name=coll_name,
        )


def run_full_benchmark(
    dataset_path: str = "data/evaluation/retrieval_queries.json",
    results_dir: str = "data/evaluation/results",
    settings: Optional[Settings] = None,
) -> List[ProviderBenchmarkResult]:
    """Runs retrieval evaluation on all 3 candidate embedding providers."""
    s = settings or get_settings()
    dataset = load_evaluation_dataset(dataset_path)
    runner = RetrievalBenchmarkRunner(dataset=dataset, settings=s)

    candidates = [
        {"provider_name": "gemini", "model_name": "gemini-embedding-001", "dimensions": 3072},
        {"provider_name": "openai", "model_name": "text-embedding-3-small", "dimensions": 1536},
        {"provider_name": "bge-m3", "model_name": "BAAI/bge-m3", "dimensions": 1024},
    ]

    results: List[ProviderBenchmarkResult] = []
    for cand in candidates:
        logger.info(f"Evaluating candidate: {cand['provider_name']} ({cand['model_name']})")
        res = runner.run_provider(
            provider_name=cand["provider_name"],
            model_name=cand["model_name"],
            dimensions=cand["dimensions"],
        )
        results.append(res)

    # Save results to JSON
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "retrieval_benchmark_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump([r.model_dump() for r in results], f, indent=2)

    # Generate Markdown Report
    report_path = out_dir / "retrieval_benchmark_report.md"
    markdown_report = generate_markdown_report(results, dataset)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(markdown_report)

    return results


def generate_markdown_report(results: List[ProviderBenchmarkResult], dataset: EvaluationDataset) -> str:
    """Generates a comprehensive Markdown report of benchmark results."""
    total_queries = len(dataset.queries)
    ans_queries = sum(1 for q in dataset.queries if q.expected_behavior == "answerable")
    unans_queries = total_queries - ans_queries

    completed_runs = [r for r in results if r.status == "completed"]
    skipped_runs = [r for r in results if r.status == "skipped"]
    failed_runs = [r for r in results if r.status == "failed"]

    lines = [
        "# Disuruhsuruh RAG — Retrieval Benchmark Report (Part 10.1)",
        "",
        "## 1. Executive Summary",
        f"- **Dataset Version**: {dataset.dataset_version}",
        f"- **Dataset Size**: {total_queries} queries ({ans_queries} answerable, {unans_queries} unanswerable/out-of-domain).",
        f"- **Execution Status**: {len(completed_runs)} completed, {len(skipped_runs)} skipped, {len(failed_runs)} failed.",
        "- **Evaluation Objective**: Provide a reproducible framework to measure dense retrieval quality, evaluate Top-K sensitivity (K=1, 3, 5), and analyze similarity thresholds.",
        "",
        "## 2. Embedding Provider Comparison",
        "",
        "| Provider | Model | Status | Recall@1 | Recall@3 | Recall@5 | Prec@1 | Prec@3 | Prec@5 | MRR@3 | Mean Latency |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    for r in results:
        if r.status != "completed":
            lines.append(f"| {r.provider_name} | {r.model_name} | {r.status} ({r.skip_reason}) | - | - | - | - | - | - | - | - |")
            continue

        m1 = r.per_k_metrics.get(1, AggregateMetrics(query_count=0))
        m3 = r.per_k_metrics.get(3, AggregateMetrics(query_count=0))
        m5 = r.per_k_metrics.get(5, AggregateMetrics(query_count=0))

        lines.append(
            f"| {r.provider_name} | {r.model_name} | {r.status} | "
            f"{m1.mean_recall_at_k:.4f} | {m3.mean_recall_at_k:.4f} | {m5.mean_recall_at_k:.4f} | "
            f"{m1.mean_precision_at_k:.4f} | {m3.mean_precision_at_k:.4f} | {m5.mean_precision_at_k:.4f} | "
            f"{m3.mean_mrr_at_k:.4f} | {m3.mean_latency_ms:.1f} ms |"
        )

    if not completed_runs:
        lines.extend([
            "",
            "> [!NOTE]",
            "> No live experiments have been executed due to missing API keys or local embedding dependencies. Numerical rankings and performance comparisons between providers remain pending until live credentials or model weights are available.",
        ])

    lines.extend([
        "",
        "## 3. Top-K Trade-off Analysis",
        "- **Theoretical Expectation**: As K increases from 1 to 5, Recall is expected to increase (capturing multi-topic queries such as Q027 and Q028) while Precision@K decreases because K is the fixed denominator.",
        "- **Provisional Engineering Recommendation**: Maintain `top_k=3` as the production baseline until empirical cross-provider benchmark data is collected.",
        "",
        "## 4. Out-of-Domain & Unanswerable Query Behavior",
    ])

    if any(r.status == "completed" and r.out_of_domain_metrics for r in results):
        for r in results:
            if r.status == "completed" and r.out_of_domain_metrics:
                ood = r.out_of_domain_metrics
                lines.append(f"- **{r.provider_name}**: Measured mean max similarity on OOD queries: `{ood.mean_max_similarity:.4f}`.")
    else:
        lines.append("- Dense retrieval in vector space always retrieves the nearest vectors even for completely unanswerable queries. Empirical score distributions remain pending live benchmark execution.")

    lines.extend([
        "",
        "## 5. Exploratory Similarity Threshold Analysis",
    ])

    if completed_runs and completed_runs[0].threshold_analysis:
        sample_r = completed_runs[0]
        lines.append(f"### Provider: {sample_r.provider_name} ({sample_r.model_name})")
        lines.append("| Threshold | Answerable Pass Rate | Unanswerable Suppression Rate | F1 Score |")
        lines.append("| :--- | :--- | :--- | :--- |")
        for th in sample_r.threshold_analysis:
            lines.append(f"| {th.threshold:.2f} | {th.answerable_pass_rate:.4f} | {th.unanswerable_suppression_rate:.4f} | {th.f1_score:.4f} |")
    else:
        lines.append("- Empirical threshold sensitivity table is omitted because live benchmark runs have not yet been executed.")

    lines.extend([
        "",
        "## 6. Recommendations",
        "- **Provisional Recommendation**: Preserve production default `retrieval_similarity_threshold=None` and `top_k=3`.",
        "- Grounded prompting in Part 8 handles unanswerable queries at the generation layer; threshold filtering should only be introduced if empirical distribution data demonstrates reliable separation without false negatives.",
        "- Provider ranking remains pending until live experiments are executed with authenticated API keys or local sentence-transformer models.",
    ])

    return "\n".join(lines)

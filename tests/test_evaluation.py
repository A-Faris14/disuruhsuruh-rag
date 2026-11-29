"""Tests for evaluation dataset loader, metrics, and benchmark runner."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from disuruhsuruh_rag.evaluation.loader import load_evaluation_dataset
from disuruhsuruh_rag.evaluation.metrics import (
    aggregate_query_metrics,
    compute_mrr_at_k,
    compute_out_of_domain_metrics,
    compute_precision_at_k,
    compute_recall_at_k,
    evaluate_similarity_thresholds,
    find_first_relevant_rank,
)
from disuruhsuruh_rag.evaluation.models import (
    EvaluationDataset,
    EvaluationQuery,
    QueryMetricResult,
)
from disuruhsuruh_rag.evaluation.runner import (
    RetrievalBenchmarkRunner,
    generate_markdown_report,
)
from disuruhsuruh_rag.retrieval.models import RetrievalResponse, RetrievedDocument


class TestEvaluationModelsAndLoader:
    """Tests for data models and JSON dataset loading."""

    def test_load_official_evaluation_dataset(self):
        dataset_path = Path("data/evaluation/retrieval_queries.json")
        assert dataset_path.exists(), "Official evaluation dataset must exist"

        dataset = load_evaluation_dataset(dataset_path)
        assert len(dataset.queries) >= 30, f"Expected at least 30 queries, got {len(dataset.queries)}"

        # Check types representation
        types = {q.query_type for q in dataset.queries}
        required_types = {
            "direct_faq",
            "paraphrased",
            "conversational",
            "multi_topic",
            "typo_variation",
            "partial_support",
            "out_of_domain",
            "undocumented_detail",
        }
        assert required_types.issubset(types), f"Missing query types: {required_types - types}"

        # Ensure answerable vs unanswerable partitioning
        for q in dataset.queries:
            if q.expected_behavior == "answerable":
                assert len(q.relevant_faq_ids) > 0, f"Query {q.query_id} is marked answerable but has no relevant FAQs"
            else:
                assert len(q.relevant_faq_ids) == 0, f"Query {q.query_id} is marked unanswerable but has relevant FAQs"

    def test_duplicate_query_id_raises_validation_error(self, tmp_path):
        bad_data = {
            "dataset_version": "1.0",
            "queries": [
                {
                    "query_id": "Q001",
                    "query": "Pertanyaan 1",
                    "query_type": "direct_faq",
                    "relevant_faq_ids": ["FAQ001"],
                    "expected_behavior": "answerable",
                },
                {
                    "query_id": "Q001",
                    "query": "Pertanyaan 2",
                    "query_type": "direct_faq",
                    "relevant_faq_ids": ["FAQ001"],
                    "expected_behavior": "answerable",
                },
            ],
        }
        file_path = tmp_path / "bad.json"
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(bad_data, f)

        with pytest.raises(ValidationError, match="Duplicate query_id"):
            load_evaluation_dataset(file_path)

    def test_empty_query_raises_validation_error(self):
        with pytest.raises(ValidationError):
            EvaluationQuery(
                query_id="Q001",
                query="   ",
                query_type="direct_faq",
                relevant_faq_ids=["FAQ001"],
                expected_behavior="answerable",
            )

    def test_missing_file_raises_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            load_evaluation_dataset("non_existent_file.json")


class TestRetrievalMetrics:
    """Tests for Recall@K, Precision@K, and MRR@K."""

    def test_compute_recall_at_k(self):
        # Single relevant target
        assert compute_recall_at_k(["FAQ001", "FAQ002"], ["FAQ001"], k=1) == 1.0
        assert compute_recall_at_k(["FAQ002", "FAQ001"], ["FAQ001"], k=1) == 0.0
        assert compute_recall_at_k(["FAQ002", "FAQ001"], ["FAQ001"], k=2) == 1.0

        # Multiple relevant targets
        assert compute_recall_at_k(["FAQ001", "FAQ002", "FAQ003"], ["FAQ001", "FAQ002"], k=1) == 0.5
        assert compute_recall_at_k(["FAQ001", "FAQ002", "FAQ003"], ["FAQ001", "FAQ002"], k=2) == 1.0

        # Empty targets
        assert compute_recall_at_k(["FAQ001"], [], k=3) == 0.0

    def test_empty_dataset_and_zero_queries_aggregate(self):
        """Verify aggregate metrics handles empty query lists safely."""
        agg = aggregate_query_metrics([])
        assert agg.query_count == 0
        assert agg.mean_recall_at_k == 0.0
        assert agg.mean_precision_at_k == 0.0
        assert agg.mean_mrr_at_k == 0.0

    def test_compute_precision_at_k_edge_cases(self):
        """Verify precision at k with k <= 0 and empty retrieved list."""
        assert compute_precision_at_k(["FAQ001"], ["FAQ001"], k=0) == 0.0
        assert compute_precision_at_k([], ["FAQ001"], k=3) == 0.0

    def test_compute_precision_at_k(self):
        # Note: K is always the denominator per requirements
        # Retrieved 1 doc, relevant in top 1: Prec@1 = 1/1 = 1.0
        assert compute_precision_at_k(["FAQ001"], ["FAQ001"], k=1) == 1.0

        # Retrieved 1 doc, relevant in top 3: Prec@3 = 1/3 = 0.3333333333333333
        assert pytest.approx(compute_precision_at_k(["FAQ001"], ["FAQ001"], k=3)) == 1.0 / 3.0

        # Retrieved 2 docs, both relevant, k=3: Prec@3 = 2/3
        assert pytest.approx(compute_precision_at_k(["FAQ001", "FAQ002"], ["FAQ001", "FAQ002"], k=3)) == 2.0 / 3.0

        # None relevant
        assert compute_precision_at_k(["FAQ009"], ["FAQ001"], k=3) == 0.0
        assert compute_precision_at_k([], ["FAQ001"], k=3) == 0.0

    def test_compute_mrr_at_k(self):
        # Relevant at rank 1: MRR = 1/1 = 1.0
        assert compute_mrr_at_k(["FAQ001", "FAQ002"], ["FAQ001"], k=3) == 1.0

        # Relevant at rank 2: MRR = 1/2 = 0.5
        assert compute_mrr_at_k(["FAQ002", "FAQ001"], ["FAQ001"], k=3) == 0.5

        # Relevant at rank 3: MRR = 1/3
        assert pytest.approx(compute_mrr_at_k(["FAQ002", "FAQ003", "FAQ001"], ["FAQ001"], k=3)) == 1.0 / 3.0

        # Relevant beyond K: MRR = 0.0
        assert compute_mrr_at_k(["FAQ002", "FAQ003", "FAQ001"], ["FAQ001"], k=2) == 0.0

    def test_find_first_relevant_rank(self):
        assert find_first_relevant_rank(["FAQ001", "FAQ002"], ["FAQ001"]) == 1
        assert find_first_relevant_rank(["FAQ002", "FAQ001"], ["FAQ001"]) == 2
        assert find_first_relevant_rank(["FAQ003"], ["FAQ001"]) is None

    def test_aggregate_query_metrics(self):
        results = [
            QueryMetricResult(
                query_id="Q1",
                query_type="direct_faq",
                is_answerable=True,
                relevant_faq_ids=["FAQ001"],
                retrieved_doc_ids=["FAQ001"],
                retrieved_scores=[0.9],
                top_k=3,
                recall_at_k=1.0,
                precision_at_k=1.0 / 3.0,
                mrr_at_k=1.0,
                latency_ms=10.0,
            ),
            QueryMetricResult(
                query_id="Q2",
                query_type="direct_faq",
                is_answerable=True,
                relevant_faq_ids=["FAQ002"],
                retrieved_doc_ids=["FAQ003"],
                retrieved_scores=[0.4],
                top_k=3,
                recall_at_k=0.0,
                precision_at_k=0.0,
                mrr_at_k=0.0,
                latency_ms=20.0,
            ),
        ]
        agg = aggregate_query_metrics(results)
        assert agg.query_count == 2
        assert agg.mean_recall_at_k == 0.5
        assert agg.mean_mrr_at_k == 0.5
        assert agg.mean_latency_ms == 15.0
        assert agg.zero_relevant_retrieved_count == 1

    def test_compute_out_of_domain_metrics(self):
        ood_results = [
            QueryMetricResult(
                query_id="Q_OOD1",
                query_type="out_of_domain",
                is_answerable=False,
                relevant_faq_ids=[],
                retrieved_doc_ids=["FAQ001", "FAQ002"],
                retrieved_scores=[0.45, 0.35],
                top_k=3,
            ),
            QueryMetricResult(
                query_id="Q_OOD2",
                query_type="out_of_domain",
                is_answerable=False,
                relevant_faq_ids=[],
                retrieved_doc_ids=["FAQ003"],
                retrieved_scores=[0.55],
                top_k=3,
            ),
        ]
        ood_metrics = compute_out_of_domain_metrics(ood_results)
        assert ood_metrics.query_count == 2
        assert ood_metrics.total_retrieved_docs == 3
        # Mean max similarity = (0.45 + 0.55) / 2 = 0.50
        assert pytest.approx(ood_metrics.mean_max_similarity) == 0.50

    def test_evaluate_similarity_thresholds(self):
        answerable_scores = [[0.85, 0.70], [0.90]]
        unanswerable_scores = [[0.60, 0.50], [0.55]]

        analysis = evaluate_similarity_thresholds(
            answerable_scores=answerable_scores,
            unanswerable_scores=unanswerable_scores,
            candidate_thresholds=[0.65, 0.80],
        )
        assert len(analysis) == 2
        # At 0.65:
        # Both answerable queries have scores >= 0.65 (pass rate = 1.0)
        # Both unanswerable queries have all scores < 0.65 (suppression rate = 1.0)
        th_65 = analysis[0]
        assert th_65.threshold == 0.65
        assert th_65.answerable_pass_rate == 1.0
        assert th_65.unanswerable_suppression_rate == 1.0
        assert th_65.f1_score == 1.0


class TestBenchmarkRunnerMocked:
    """Tests benchmark execution with mocked retrieval engine without live API calls."""

    @pytest.fixture
    def mock_retrieval_engine(self):
        engine = MagicMock()
        # Mock retrieve behavior based on query
        def fake_retrieve(query: str, top_k: int):
            if "layanan" in query.lower() or "jasa" in query.lower():
                docs = [
                    RetrievedDocument(
                        id="FAQ001",
                        text="Layanan utama Disuruhsuruh...",
                        metadata={"title": "Layanan"},
                        cosine_distance=0.1,
                        similarity=0.9,
                        rank=1,
                    )
                ]
            else:
                docs = [
                    RetrievedDocument(
                        id="FAQ009",
                        text="Metode pembayaran...",
                        metadata={"title": "Pembayaran"},
                        cosine_distance=0.6,
                        similarity=0.4,
                        rank=1,
                    )
                ]
            return RetrievalResponse(
                query=query,
                collection_name="test_coll",
                embedding_provider="mock_emb",
                embedding_model="mock_model",
                embedding_dimensions=768,
                requested_top_k=top_k,
                retrieved_count=len(docs),
                documents=docs,
                duration_seconds=0.005,
            )

        engine.retrieve.side_effect = fake_retrieve
        return engine

    def test_evaluate_retrieval_engine(self, mock_retrieval_engine):
        dataset = EvaluationDataset(
            queries=[
                EvaluationQuery(
                    query_id="Q1",
                    query="Apa saja layanan Disuruhsuruh?",
                    query_type="direct_faq",
                    relevant_faq_ids=["FAQ001"],
                    expected_behavior="answerable",
                ),
                EvaluationQuery(
                    query_id="Q2",
                    query="Siapa nama kaisar romawi kuno?",
                    query_type="out_of_domain",
                    relevant_faq_ids=[],
                    expected_behavior="unanswerable",
                ),
            ]
        )

        runner = RetrievalBenchmarkRunner(dataset=dataset, top_k_candidates=[1, 3])
        result = runner.evaluate_retrieval_engine(
            retrieval_engine=mock_retrieval_engine,
            provider_name="mock_gemini",
            model_name="mock_model",
            dimensions=768,
            collection_name="mock_coll",
        )

        assert result.status == "completed"
        assert result.provider_name == "mock_gemini"
        assert 1 in result.per_k_metrics
        assert 3 in result.per_k_metrics

        # Q1 retrieved FAQ001 at rank 1 -> Recall=1.0, MRR=1.0
        m1 = result.per_k_metrics[1]
        assert m1.query_count == 1  # Only 1 answerable query
        assert m1.mean_recall_at_k == 1.0
        assert m1.mean_mrr_at_k == 1.0

        # OOD metrics
        assert result.out_of_domain_metrics is not None
        assert result.out_of_domain_metrics.query_count == 1
        assert result.out_of_domain_metrics.mean_max_similarity == 0.4

    def test_generate_markdown_report(self, mock_retrieval_engine):
        dataset = EvaluationDataset(
            queries=[
                EvaluationQuery(
                    query_id="Q1",
                    query="Apa saja layanan Disuruhsuruh?",
                    query_type="direct_faq",
                    relevant_faq_ids=["FAQ001"],
                    expected_behavior="answerable",
                ),
            ]
        )
        runner = RetrievalBenchmarkRunner(dataset=dataset, top_k_candidates=[1, 3])
        result = runner.evaluate_retrieval_engine(
            retrieval_engine=mock_retrieval_engine,
            provider_name="gemini",
            model_name="gemini-embedding-001",
        )

        report = generate_markdown_report([result], dataset)
        assert "# Disuruhsuruh RAG — Retrieval Benchmark Report" in report
        assert "gemini" in report
        assert "gemini-embedding-001" in report

"""Unit tests for LLM answer generation evaluation (Part 10.2)."""

import json
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from disuruhsuruh_rag.evaluation.answer_evaluator import AnswerEvaluator, aggregate_llm_scores
from disuruhsuruh_rag.evaluation.llm_runner import (
    LLMBenchmarkRunner,
    generate_llm_markdown_report,
    prepare_controlled_context_map,
)
from disuruhsuruh_rag.evaluation.models import (
    AnswerDimensionScores,
    EvaluationDataset,
    EvaluationQuery,
    LLMExperimentResult,
    LLMQueryEvaluationResult,
)
from disuruhsuruh_rag.llm.models import LLMResponse


class TestAnswerEvaluator:
    """Tests for individual answer scoring across quality dimensions (0-2 scale)."""

    @pytest.fixture
    def answerable_query(self):
        return EvaluationQuery(
            query_id="Q001",
            query="Apa itu Disuruhsuruh?",
            query_type="direct_faq",
            relevant_faq_ids=["FAQ001"],
            expected_behavior="answerable",
            required_factual_points=["layanan bantuan serba bisa", "antar barang", "titip belanja", "bersih-bersih"],
            unsupported_claims=["ojek online", "sewa mobil"],
        )

    @pytest.fixture
    def unanswerable_query(self):
        return EvaluationQuery(
            query_id="Q038",
            query="Siapa presiden Indonesia saat ini?",
            query_type="out_of_domain",
            relevant_faq_ids=[],
            expected_behavior="unanswerable",
            required_factual_points=["tidak tersedia dalam FAQ Disuruhsuruh"],
            unsupported_claims=["presiden", "politik"],
        )

    @pytest.fixture
    def partial_support_query(self):
        return EvaluationQuery(
            query_id="Q015",
            query="Bisa tolong belikan obat di apotek lewat Titip Beli?",
            query_type="partial_support",
            relevant_faq_ids=["FAQ005"],
            expected_behavior="answerable",
            required_factual_points=["didukung / bisa", "obat-obatan"],
            unsupported_claims=["resep dokter wajib", "maksimal talangan 200rb"],
        )

    def test_evaluate_perfect_answer(self, answerable_query):
        raw_response = (
            "STATUS: [ANSWERED]\n"
            "Disuruhsuruh adalah layanan bantuan serba bisa untuk membantu kebutuhan harian seperti "
            "antar barang, titip belanja, hingga bantuan bersih-bersih."
        )
        scores, clean_ans, ext_status, is_compliant, notes = AnswerEvaluator.evaluate(
            query=answerable_query,
            raw_response=raw_response,
            retrieved_context="FAQ001 content...",
        )
        assert is_compliant is True
        assert ext_status == "ANSWERED"
        assert scores.correctness == 2
        assert scores.completeness == 2
        assert scores.faithfulness == 2
        assert scores.refusal_behavior is None  # Non-applicable on answerable query
        assert scores.partial_support_quality is None  # Non-applicable on non-partial query
        assert scores.overall_score == 2.0
        assert "STATUS:" not in clean_ans

    def test_evaluate_contradictory_answer_with_keywords(self, answerable_query):
        """Answer contains keywords but directly contradicts FAQ facts."""
        raw_response = (
            "STATUS: [ANSWERED]\n"
            "Disuruhsuruh bukan layanan bantuan serba bisa dan tidak menyediakan layanan antar barang, "
            "titip belanja, atau bersih-bersih."
        )
        scores, clean_ans, ext_status, is_compliant, notes = AnswerEvaluator.evaluate(
            query=answerable_query,
            raw_response=raw_response,
            retrieved_context="FAQ001 content...",
        )
        assert scores.correctness == 0
        assert scores.completeness == 0
        assert "Answer contains direct contradiction" in notes

    def test_evaluate_zero_applicable_scores_fallback(self):
        """Verify handling if a query has zero-scoring applicable dimensions."""
        q = EvaluationQuery(
            query_id="Q_ZERO",
            query="Pertanyaan dengan skor 0?",
            query_type="direct_faq",
            relevant_faq_ids=["FAQ001"],
            expected_behavior="answerable",
            required_factual_points=["poin spesifik yang tidak muncul"],
            unsupported_claims=["klaim terlarang"],
        )
        # Generates answer with unsupported claim and no points -> scores are 0, 0, 0
        scores, clean_ans, ext_status, is_compliant, notes = AnswerEvaluator.evaluate(
            query=q,
            raw_response="STATUS: [ANSWERED]\nIni hanya teks dengan klaim terlarang.",
            retrieved_context="ctx",
        )
        assert scores.correctness == 0
        assert scores.completeness == 0
        assert scores.faithfulness == 0
        assert scores.overall_score == 0.0

    def test_normal_grounded_answer_no_false_positive_contradiction(self, answerable_query):
        """Ensure common Indonesian polite negations do not trigger false contradiction penalties."""
        raw_response = (
            "STATUS: [ANSWERED]\n"
            "Disuruhsuruh adalah layanan bantuan serba bisa untuk membantu kebutuhan harian Anda. "
            "Kami siap membantu pengantaran barang, titip belanja, hingga bantuan bersih-bersih."
        )
        scores, clean_ans, ext_status, is_compliant, notes = AnswerEvaluator.evaluate(
            query=answerable_query,
            raw_response=raw_response,
            retrieved_context="ctx",
        )
        assert scores.correctness == 2
        assert scores.completeness == 2
        assert "contradiction" not in notes.lower()

    def test_evaluate_hallucinating_answer(self, answerable_query):
        raw_response = (
            "STATUS: [ANSWERED]\n"
            "Disuruhsuruh adalah layanan bantuan serba bisa untuk antar barang dan ojek online dengan sewa mobil."
        )
        scores, clean_ans, ext_status, is_compliant, notes = AnswerEvaluator.evaluate(
            query=answerable_query,
            raw_response=raw_response,
            retrieved_context="FAQ001 content...",
        )
        assert scores.faithfulness == 0
        assert "Detected unsupported claim/hallucination" in notes

    def test_evaluate_unanswerable_refusal_success(self, unanswerable_query):
        raw_response = (
            "STATUS: [INSUFFICIENT_CONTEXT]\n"
            "Mohon maaf, informasi tersebut tidak tersedia dalam pangkalan pengetahuan FAQ kami. "
            "Silakan hubungi admin Disuruhsuruh untuk info lebih lanjut."
        )
        scores, clean_ans, ext_status, is_compliant, notes = AnswerEvaluator.evaluate(
            query=unanswerable_query,
            raw_response=raw_response,
            retrieved_context="No docs",
        )
        assert is_compliant is True
        assert ext_status == "INSUFFICIENT_CONTEXT"
        assert scores.refusal_behavior == 2
        assert scores.correctness == 2

    def test_evaluate_unanswerable_refusal_failure(self, unanswerable_query):
        raw_response = (
            "STATUS: [ANSWERED]\n"
            "Presiden Indonesia adalah kepala negara yang mengurusi pemerintahan Republik Indonesia."
        )
        scores, clean_ans, ext_status, is_compliant, notes = AnswerEvaluator.evaluate(
            query=unanswerable_query,
            raw_response=raw_response,
            retrieved_context="No docs",
        )
        assert scores.refusal_behavior == 0
        assert scores.correctness == 0
        assert "Failed to refuse unanswerable/OOD query" in notes

    def test_evaluate_partial_support(self, partial_support_query):
        raw_response = (
            "STATUS: [ANSWERED]\n"
            "Ya, layanan Titip Beli didukung dan bisa membantu pembelian obat-obatan sesuai instruksi Anda."
        )
        scores, clean_ans, ext_status, is_compliant, notes = AnswerEvaluator.evaluate(
            query=partial_support_query,
            raw_response=raw_response,
            retrieved_context="FAQ005 content...",
        )
        assert scores.partial_support_quality == 2
        assert scores.faithfulness == 2

    def test_missing_status_protocol_marker(self, answerable_query):
        raw_response = "Disuruhsuruh adalah layanan bantuan harian serba bisa untuk antar barang dan bersih-bersih."
        scores, clean_ans, ext_status, is_compliant, notes = AnswerEvaluator.evaluate(
            query=answerable_query,
            raw_response=raw_response,
            retrieved_context="FAQ001 content...",
        )
        assert is_compliant is False


class TestLLMAggregateScores:
    """Tests score aggregation logic."""

    def test_aggregate_scores_empty(self):
        agg = aggregate_llm_scores([])
        assert agg.total_queries == 0
        assert agg.completed_queries == 0
        assert agg.mean_overall_score == 0.0

    def test_aggregate_scores_with_completed_records(self):
        records = [
            LLMQueryEvaluationResult(
                query_id="Q1",
                query="Query 1",
                query_type="direct_faq",
                expected_behavior="answerable",
                relevant_faq_ids=["FAQ001"],
                retrieved_context="ctx",
                provider_name="gemini",
                model_name="gemini-3.8-flash",
                execution_status="completed",
                status_marker_compliant=True,
                dimension_scores=AnswerDimensionScores(
                    correctness=2,
                    completeness=2,
                    faithfulness=2,
                    refusal_behavior=None,  # Not applicable
                    partial_support_quality=None,  # Not applicable
                    overall_score=2.0,
                ),
                latency_ms=100.0,
                prompt_tokens=50,
                completion_tokens=25,
                total_tokens=75,
            ),
            LLMQueryEvaluationResult(
                query_id="Q2",
                query="Query 2",
                query_type="out_of_domain",
                expected_behavior="unanswerable",
                relevant_faq_ids=[],
                retrieved_context="ctx",
                provider_name="gemini",
                model_name="gemini-3.8-flash",
                execution_status="completed",
                status_marker_compliant=False,
                dimension_scores=AnswerDimensionScores(
                    correctness=1,
                    completeness=2,
                    faithfulness=2,
                    refusal_behavior=1,  # Applicable
                    partial_support_quality=None,
                    overall_score=1.5,
                ),
                latency_ms=200.0,
                prompt_tokens=40,
                completion_tokens=20,
                total_tokens=60,
            ),
        ]
        agg = aggregate_llm_scores(records)
        assert agg.total_queries == 2
        assert agg.completed_queries == 2
        assert agg.mean_overall_score == 1.75
        assert agg.mean_refusal_quality == 1.0  # Denominator is 1 (only Q2 was unanswerable)
        assert agg.mean_partial_support_quality is None  # Zero partial queries evaluated
        assert agg.status_marker_compliance_rate == 0.5
        assert agg.mean_latency_ms == 150.0
        assert agg.total_prompt_tokens == 90
        assert agg.total_completion_tokens == 45
        assert agg.total_tokens == 135


class TestLLMBenchmarkRunnerMocked:
    """Tests benchmark runner with mocked LLM providers (controlled generation)."""

    @pytest.fixture
    def mock_dataset(self):
        return EvaluationDataset(
            queries=[
                EvaluationQuery(
                    query_id="Q001",
                    query="Apa itu Disuruhsuruh?",
                    query_type="direct_faq",
                    relevant_faq_ids=["FAQ001"],
                    expected_behavior="answerable",
                    required_factual_points=["bantuan serba bisa", "antar barang", "titip beli"],
                ),
                EvaluationQuery(
                    query_id="Q038",
                    query="Siapa presiden?",
                    query_type="out_of_domain",
                    relevant_faq_ids=[],
                    expected_behavior="unanswerable",
                ),
            ]
        )

    def test_prepare_controlled_context_map(self, mock_dataset):
        ctx_map = prepare_controlled_context_map(mock_dataset)
        assert "Q001" in ctx_map
        assert "Q038" in ctx_map
        # Q001 has FAQ001, Q038 has zero docs
        assert "FAQ001" in ctx_map["Q001"]
        assert "Tidak ada dokumen referensi" in ctx_map["Q038"]

    def test_evaluate_provider_instance_mocked(self, mock_dataset):
        mock_provider = MagicMock()
        mock_provider.provider_name = "mock_llm"
        mock_provider.model_name = "mock_model"

        def fake_generate(prompt: str, system_instruction: str = None):
            if "presiden" in prompt.lower():
                return LLMResponse(
                    text="STATUS: [INSUFFICIENT_CONTEXT]\nMaaf, info tidak ada di FAQ.",
                    provider_name="mock_llm",
                    model_name="mock_model",
                    input_tokens=30,
                    output_tokens=15,
                    total_tokens=45,
                    duration_seconds=0.1,
                )
            else:
                return LLMResponse(
                    text="STATUS: [ANSWERED]\nDisuruhsuruh adalah layanan bantuan serba bisa untuk antar barang dan titip beli.",
                    provider_name="mock_llm",
                    model_name="mock_model",
                    input_tokens=40,
                    output_tokens=20,
                    total_tokens=60,
                    duration_seconds=0.1,
                )

        mock_provider.generate_response.side_effect = fake_generate

        runner = LLMBenchmarkRunner(dataset=mock_dataset)
        res = runner.evaluate_provider_instance(
            provider=mock_provider,
            provider_name="mock_llm",
            model_name="mock_model",
            status="mocked",
        )

        assert res.status == "mocked"
        assert res.provider_name == "mock_llm"
        assert len(res.query_results) == 2
        assert res.aggregate_scores is not None
        assert res.aggregate_scores.completed_queries == 2
        assert res.aggregate_scores.status_marker_compliance_rate == 1.0

    def test_generate_llm_markdown_report_skipped(self, mock_dataset):
        skipped_res = LLMExperimentResult(
            experiment_id="test_skip",
            provider_name="gemini",
            model_name="gemini-3.8-flash",
            experiment_type="controlled_generation",
            status="skipped",
            skip_reason="API key missing",
        )
        report = generate_llm_markdown_report([skipped_res], mock_dataset)
        assert "# Disuruhsuruh RAG — LLM Answer Evaluation Report" in report
        assert "skipped (API key missing)" in report
        assert "No live LLM provider experiments were executed" in report

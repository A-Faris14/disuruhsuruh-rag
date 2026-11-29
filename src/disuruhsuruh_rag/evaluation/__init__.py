"""Evaluation package public exports."""

from disuruhsuruh_rag.evaluation.models import (
    AggregateMetrics,
    AnswerDimensionScores,
    EvaluationDataset,
    EvaluationQuery,
    LLMAggregateScores,
    LLMExperimentResult,
    LLMQueryEvaluationResult,
    OutOfDomainMetrics,
    ProviderBenchmarkResult,
    QueryMetricResult,
    ThresholdAnalysis,
)
from disuruhsuruh_rag.evaluation.loader import load_evaluation_dataset
from disuruhsuruh_rag.evaluation.metrics import (
    aggregate_query_metrics,
    compute_mrr_at_k,
    compute_out_of_domain_metrics,
    compute_precision_at_k,
    compute_recall_at_k,
    evaluate_similarity_thresholds,
)
from disuruhsuruh_rag.evaluation.runner import (
    RetrievalBenchmarkRunner,
    generate_markdown_report,
    run_full_benchmark,
)
from disuruhsuruh_rag.evaluation.answer_evaluator import (
    AnswerEvaluator,
    aggregate_llm_scores,
)
from disuruhsuruh_rag.evaluation.llm_runner import (
    LLMBenchmarkRunner,
    generate_llm_markdown_report,
    prepare_controlled_context_map,
    run_full_llm_benchmark,
)

__all__ = [
    # Models
    "AggregateMetrics",
    "AnswerDimensionScores",
    "EvaluationDataset",
    "EvaluationQuery",
    "LLMAggregateScores",
    "LLMExperimentResult",
    "LLMQueryEvaluationResult",
    "OutOfDomainMetrics",
    "ProviderBenchmarkResult",
    "QueryMetricResult",
    "ThresholdAnalysis",
    # Loader
    "load_evaluation_dataset",
    # Retrieval Metrics
    "compute_recall_at_k",
    "compute_precision_at_k",
    "compute_mrr_at_k",
    "aggregate_query_metrics",
    "compute_out_of_domain_metrics",
    "evaluate_similarity_thresholds",
    "RetrievalBenchmarkRunner",
    "generate_markdown_report",
    "run_full_benchmark",
    # LLM Answer Evaluation
    "AnswerEvaluator",
    "aggregate_llm_scores",
    "LLMBenchmarkRunner",
    "prepare_controlled_context_map",
    "generate_llm_markdown_report",
    "run_full_llm_benchmark",
]

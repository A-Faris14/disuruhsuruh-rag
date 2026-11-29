"""Data models for retrieval and LLM generation evaluation."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


class EvaluationQuery(BaseModel):
    """Represents a single query in the evaluation dataset."""

    query_id: str = Field(..., description="Unique query identifier, e.g. Q001")
    query: str = Field(..., min_length=1, description="Raw query string submitted by user")
    query_type: Literal[
        "direct_faq",
        "paraphrased",
        "conversational",
        "multi_topic",
        "typo_variation",
        "partial_support",
        "out_of_domain",
        "undocumented_detail",
    ] = Field(..., description="Query category")
    relevant_faq_ids: List[str] = Field(
        default_factory=list,
        description="List of relevant FAQ IDs (e.g. ['FAQ001']). Empty for out_of_domain or unanswerable queries.",
    )
    expected_behavior: Literal["answerable", "unanswerable"] = Field(
        ..., description="Expected behavior: answerable or unanswerable"
    )
    notes: Optional[str] = Field(default=None, description="Additional context or rationale")

    # Generation-specific evaluation metadata (Part 10.2)
    expected_answer_criteria: Optional[str] = Field(
        default=None,
        description="High-level description of what the response should communicate.",
    )
    required_factual_points: List[str] = Field(
        default_factory=list,
        description="List of core factual concepts that should be present in an answerable response.",
    )
    unsupported_claims: List[str] = Field(
        default_factory=list,
        description="Claims or hallucinations that must NOT be invented in the response.",
    )

    @field_validator("query")
    @classmethod
    def validate_query_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Query string cannot be empty or whitespace only.")
        return v.strip()


class EvaluationDataset(BaseModel):
    """Container for the evaluation dataset."""

    dataset_version: str = Field(default="1.0", description="Dataset schema version")
    description: str = Field(default="", description="Dataset description")
    queries: List[EvaluationQuery] = Field(..., description="List of evaluation queries")

    @field_validator("queries")
    @classmethod
    def validate_unique_query_ids(cls, queries: List[EvaluationQuery]) -> List[EvaluationQuery]:
        seen_ids = set()
        for q in queries:
            if q.query_id in seen_ids:
                raise ValueError(f"Duplicate query_id found: '{q.query_id}'")
            seen_ids.add(q.query_id)
        return queries


# ---------------------------------------------------------------------------
# Retrieval Evaluation Models (Part 10.1)
# ---------------------------------------------------------------------------

class QueryMetricResult(BaseModel):
    """Individual query retrieval metrics."""

    query_id: str
    query_type: str
    is_answerable: bool
    relevant_faq_ids: List[str]
    retrieved_doc_ids: List[str]
    retrieved_scores: List[float]
    top_k: int
    recall_at_k: Optional[float] = None
    precision_at_k: Optional[float] = None
    mrr_at_k: Optional[float] = None
    first_relevant_rank: Optional[int] = None
    latency_ms: float = 0.0


class AggregateMetrics(BaseModel):
    """Aggregate metrics across a set of queries."""

    query_count: int
    mean_recall_at_k: float = 0.0
    mean_precision_at_k: float = 0.0
    mean_mrr_at_k: float = 0.0
    mean_latency_ms: float = 0.0
    zero_retrieval_count: int = 0
    zero_relevant_retrieved_count: int = 0


class OutOfDomainMetrics(BaseModel):
    """Metrics tracking behavior on out-of-domain / unanswerable queries."""

    query_count: int
    total_retrieved_docs: int = 0
    mean_retrieved_docs_per_query: float = 0.0
    mean_max_similarity: float = 0.0
    similarity_distribution: List[float] = Field(default_factory=list)


class ThresholdAnalysis(BaseModel):
    """Analysis of similarity thresholds for separating relevant from irrelevant/OOD docs."""

    threshold: float
    answerable_pass_rate: float
    unanswerable_suppression_rate: float
    f1_score: float


class ProviderBenchmarkResult(BaseModel):
    """Retrieval benchmark results for a single embedding provider across various K."""

    provider_name: str
    model_name: str
    dimensions: Optional[int] = None
    collection_name: str
    status: Literal["completed", "skipped", "failed", "mocked"]
    skip_reason: Optional[str] = None
    per_k_metrics: Dict[int, AggregateMetrics] = Field(default_factory=dict)
    out_of_domain_metrics: Optional[OutOfDomainMetrics] = None
    threshold_analysis: List[ThresholdAnalysis] = Field(default_factory=list)
    query_details: List[QueryMetricResult] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# LLM Answer Generation Evaluation Models (Part 10.2)
# ---------------------------------------------------------------------------

class AnswerDimensionScores(BaseModel):
    """Detailed score breakdown across 0-2 scale for each quality dimension.

    Scale:
      0: Incorrect or unacceptable
      1: Partially correct or incomplete
      2: Correct and satisfactory
      None: Not applicable for this query type (e.g. refusal_behavior for answerable queries,
            partial_support_quality for non-partial queries).
    """

    correctness: int = Field(..., ge=0, le=2, description="Factual correctness against retrieved context")
    completeness: int = Field(..., ge=0, le=2, description="Coverage of required factual points")
    faithfulness: int = Field(..., ge=0, le=2, description="Absence of hallucinations and undocumented claims")
    refusal_behavior: Optional[int] = Field(
        default=None, ge=0, le=2, description="Appropriate refusal for unanswerable/OOD queries (None if answerable)"
    )
    partial_support_quality: Optional[int] = Field(
        default=None, ge=0, le=2, description="Correct handling of partial-support boundaries (None if not partial)"
    )
    overall_score: float = Field(..., ge=0.0, le=2.0, description="Mean score across applicable dimensions only")


class LLMQueryEvaluationResult(BaseModel):
    """Human-reviewable individual LLM evaluation record for a single query."""

    query_id: str
    query: str
    query_type: str
    expected_behavior: Literal["answerable", "unanswerable"]
    relevant_faq_ids: List[str]
    retrieved_context: str

    provider_name: str
    model_name: str
    execution_status: Literal["completed", "skipped", "failed", "mocked"]
    error_message: Optional[str] = None

    raw_response: str = ""
    parsed_answer: str = ""
    extracted_status: Optional[str] = None  # ANSWERED, INSUFFICIENT_CONTEXT, or None
    status_marker_compliant: bool = False   # Did it provide valid protocol status line?

    dimension_scores: Optional[AnswerDimensionScores] = None
    evaluation_notes: str = ""

    latency_ms: float = 0.0
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None


class LLMAggregateScores(BaseModel):
    """Aggregated score summary for an LLM provider."""

    total_queries: int
    completed_queries: int
    mean_overall_score: float = 0.0
    mean_correctness: float = 0.0
    mean_completeness: float = 0.0
    mean_faithfulness: float = 0.0
    mean_refusal_quality: Optional[float] = None
    mean_partial_support_quality: Optional[float] = None
    status_marker_compliance_rate: float = 0.0

    mean_latency_ms: float = 0.0
    total_prompt_tokens: Optional[int] = None
    total_completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None

    # Sample size counts for explicit transparency
    answerable_count: int = 0
    unanswerable_count: int = 0
    partial_support_count: int = 0


class LLMExperimentResult(BaseModel):
    """Complete evaluation result for an LLM provider across all queries."""

    experiment_id: str
    provider_name: str
    model_name: str
    experiment_type: Literal["controlled_generation", "end_to_end"]
    status: Literal["completed", "skipped", "failed", "mocked"]
    skip_reason: Optional[str] = None

    aggregate_scores: Optional[LLMAggregateScores] = None
    query_results: List[LLMQueryEvaluationResult] = Field(default_factory=list)

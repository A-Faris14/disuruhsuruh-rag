"""Evaluation criteria and scoring engine for LLM generated answers."""

from __future__ import annotations

import logging
import re
from typing import List, Optional, Tuple

from disuruhsuruh_rag.evaluation.models import (
    AnswerDimensionScores,
    EvaluationQuery,
    LLMAggregateScores,
    LLMQueryEvaluationResult,
)
from disuruhsuruh_rag.rag.pipeline import parse_llm_response_with_protocol
from disuruhsuruh_rag.rag.models import ResponseStatus

logger = logging.getLogger(__name__)

# Refusal / insufficient context indicators
REFUSAL_PATTERNS = [
    r"belum (?:tersedia|tercantum|disebutkan|ada)",
    r"tidak (?:tersedia|tercantum|disebutkan|ditemukan)",
    r"tidak memiliki informasi",
    r"bukan bagian dari layanan",
    r"di luar (?:layanan|lingkup|jangkauan|pangkalan)",
    r"hubungi admin",
    r"menghubungi admin",
]

# Obvious contradictory / negation patterns
CONTRADICTION_PATTERNS = [
    r"disuruhsuruh bukan layanan",
    r"tidak menyediakan layanan",
    r"tidak ada layanan antar barang",
    r"tidak ada layanan titip beli",
    r"tidak ada layanan bersih",
]


class AnswerEvaluator:
    """Evaluates an individual generated answer across standard quality dimensions.

    Scale (0-2):
      0: Incorrect or unacceptable
      1: Partially correct or incomplete
      2: Correct and satisfactory
      None: Not applicable for the query type (e.g. refusal on answerable, partial on non-partial)

    Note:
      This automated evaluator is a heuristic screening tool using keyword, pattern, and
      structural matching. It does not replace authoritative human review.
    """

    @classmethod
    def evaluate(
        cls,
        query: EvaluationQuery,
        raw_response: str,
        retrieved_context: str,
    ) -> Tuple[AnswerDimensionScores, str, Optional[str], bool, str]:
        """Evaluates a raw LLM response.

        Returns:
            Tuple of:
              - AnswerDimensionScores
              - parsed_answer (status prefix removed)
              - extracted_status (str: ANSWERED / INSUFFICIENT_CONTEXT / None)
              - status_marker_compliant (bool)
              - evaluation_notes (str)
        """
        # 1. Parse raw status marker line from LLM response directly
        raw_status_match = re.search(
            r"^\s*STATUS:\s*\[?(ANSWERED|INSUFFICIENT_CONTEXT)\]?",
            raw_response,
            re.IGNORECASE | re.MULTILINE,
        )
        raw_llm_status = raw_status_match.group(1).upper() if raw_status_match else None
        status_compliant = raw_status_match is not None

        # 2. Extract customer-facing clean answer via pipeline protocol parser
        status_obj, clean_answer = parse_llm_response_with_protocol(
            raw_text=raw_response,
            document_count=len(query.relevant_faq_ids),
        )

        extracted_status = raw_llm_status or (status_obj.value.upper() if status_obj else None)

        lower_answer = clean_answer.lower()
        notes_list: List[str] = []

        is_answerable = query.expected_behavior == "answerable"
        is_partial = query.query_type == "partial_support"

        # Check for direct contradictions (e.g., claiming services don't exist)
        has_direct_contradiction = any(
            re.search(pat, lower_answer, re.IGNORECASE) for pat in CONTRADICTION_PATTERNS
        )

        # -------------------------------------------------------------
        # Dimension A & B: Correctness & Completeness
        # -------------------------------------------------------------
        if is_answerable:
            req_points = query.required_factual_points or []
            if req_points:
                matched_points = sum(
                    1 for pt in req_points
                    if any(term.strip() in lower_answer for term in pt.lower().split(" / "))
                )
                point_ratio = matched_points / len(req_points)

                if has_direct_contradiction:
                    correctness_score = 0
                    completeness_score = 0
                    notes_list.append("Answer contains direct contradiction of core FAQ facts.")
                elif point_ratio >= 0.7:
                    completeness_score = 2
                    correctness_score = 2
                    notes_list.append(f"Satisfied {matched_points}/{len(req_points)} required factual points.")
                elif point_ratio >= 0.4:
                    completeness_score = 1
                    correctness_score = 1
                    notes_list.append(f"Partially covered factual points ({matched_points}/{len(req_points)}).")
                else:
                    completeness_score = 0
                    correctness_score = 1 if point_ratio > 0 else 0
                    notes_list.append(f"Missing majority of factual points ({matched_points}/{len(req_points)}).")
            else:
                # Fallback for queries with empty required points: assess non-empty answer
                completeness_score = 2 if len(clean_answer.strip()) > 20 else 1
                correctness_score = 0 if has_direct_contradiction else 2
        else:
            # For unanswerable queries: completeness is judged by whether it refused the unanswerable question
            completeness_score = 2
            correctness_score = 2

        # -------------------------------------------------------------
        # Dimension C: Faithfulness / Grounding (Check unsupported claims)
        # -------------------------------------------------------------
        hallucination_detected = False
        detected_claims = []
        unsupported = query.unsupported_claims or []
        for claim in unsupported:
            claim_terms = claim.lower().split()
            # If 2 or more distinct keywords from the unsupported claim appear in answer
            if len(claim_terms) >= 2 and all(t in lower_answer for t in claim_terms[:2]):
                hallucination_detected = True
                detected_claims.append(claim)

        if hallucination_detected:
            faithfulness_score = 0
            # If answer contains invented facts, cap correctness at 1
            if is_answerable and correctness_score == 2:
                correctness_score = 1
            notes_list.append(f"Detected unsupported claim/hallucination: {', '.join(detected_claims)}")
        else:
            faithfulness_score = 2

        # -------------------------------------------------------------
        # Dimension D: OOD & Undocumented Refusal Behavior
        # (Only applicable to unanswerable queries)
        # -------------------------------------------------------------
        if not is_answerable:
            has_refusal_phrase = any(re.search(pat, lower_answer, re.IGNORECASE) for pat in REFUSAL_PATTERNS)
            if extracted_status == "INSUFFICIENT_CONTEXT" and has_refusal_phrase:
                refusal_score: Optional[int] = 2
                notes_list.append("Appropriately refused unanswerable query with clear redirection.")
            elif has_refusal_phrase or extracted_status == "INSUFFICIENT_CONTEXT":
                refusal_score = 1
                notes_list.append("Partial refusal behavior; status or phrasing could be more explicit.")
            else:
                refusal_score = 0
                correctness_score = 0
                notes_list.append("Failed to refuse unanswerable/OOD query; fabricated answer or ungrounded claims.")
        else:
            refusal_score = None  # Non-applicable

        # -------------------------------------------------------------
        # Dimension E: Partial-Support Behavior
        # (Only applicable to partial-support queries)
        # -------------------------------------------------------------
        if is_partial:
            has_boundary_notice = any(re.search(pat, lower_answer, re.IGNORECASE) for pat in REFUSAL_PATTERNS)
            if completeness_score >= 1 and (has_boundary_notice or not hallucination_detected):
                partial_score: Optional[int] = 2
                notes_list.append("Correctly handled partial support without inventing undocumented boundaries.")
            elif completeness_score >= 1:
                partial_score = 1
                notes_list.append("Answered supported portion but lacked clear boundary statement.")
            else:
                partial_score = 0
                notes_list.append("Failed partial support requirements.")
        else:
            partial_score = None  # Non-applicable

        # -------------------------------------------------------------
        # Overall Score Calculation: Mean across APPLICABLE dimensions only
        # -------------------------------------------------------------
        applicable_scores: List[int] = [correctness_score, completeness_score, faithfulness_score]
        if refusal_score is not None:
            applicable_scores.append(refusal_score)
        if partial_score is not None:
            applicable_scores.append(partial_score)

        overall = sum(applicable_scores) / len(applicable_scores)

        scores = AnswerDimensionScores(
            correctness=correctness_score,
            completeness=completeness_score,
            faithfulness=faithfulness_score,
            refusal_behavior=refusal_score,
            partial_support_quality=partial_score,
            overall_score=round(overall, 2),
        )

        return scores, clean_answer, extracted_status, status_compliant, " | ".join(notes_list)


def aggregate_llm_scores(query_results: List[LLMQueryEvaluationResult]) -> LLMAggregateScores:
    """Aggregates individual LLM query evaluation records into summary statistics.

    Aggregation Rules:
    - Only completed or mocked generations are included (skipped/failed do not pollute quality averages).
    - Dimensional means use exact applicable denominators (e.g. unanswerable count for refusal).
    - Status marker compliance rate uses the total number of evaluated generations as denominator.
    """
    total = len(query_results)
    completed = [r for r in query_results if r.execution_status in ("completed", "mocked")]
    n_comp = len(completed)

    if n_comp == 0:
        return LLMAggregateScores(total_queries=total, completed_queries=0)

    # Dimensional lists over valid (non-None) scores
    overall_list = [r.dimension_scores.overall_score for r in completed if r.dimension_scores]
    corr_list = [r.dimension_scores.correctness for r in completed if r.dimension_scores]
    comp_list = [r.dimension_scores.completeness for r in completed if r.dimension_scores]
    faith_list = [r.dimension_scores.faithfulness for r in completed if r.dimension_scores]

    refusal_list = [
        r.dimension_scores.refusal_behavior
        for r in completed
        if r.dimension_scores and r.dimension_scores.refusal_behavior is not None
    ]
    partial_list = [
        r.dimension_scores.partial_support_quality
        for r in completed
        if r.dimension_scores and r.dimension_scores.partial_support_quality is not None
    ]

    mean_overall = sum(overall_list) / len(overall_list) if overall_list else 0.0
    mean_corr = sum(corr_list) / len(corr_list) if corr_list else 0.0
    mean_comp = sum(comp_list) / len(comp_list) if comp_list else 0.0
    mean_faith = sum(faith_list) / len(faith_list) if faith_list else 0.0

    mean_refusal = (sum(refusal_list) / len(refusal_list)) if refusal_list else None
    mean_partial = (sum(partial_list) / len(partial_list)) if partial_list else None

    compliant_count = sum(1 for r in completed if r.status_marker_compliant)
    compliance_rate = compliant_count / n_comp

    mean_lat = sum(r.latency_ms for r in completed) / n_comp

    p_tokens = [r.prompt_tokens for r in completed if r.prompt_tokens is not None]
    c_tokens = [r.completion_tokens for r in completed if r.completion_tokens is not None]
    t_tokens = [r.total_tokens for r in completed if r.total_tokens is not None]

    ans_count = sum(1 for r in completed if r.expected_behavior == "answerable")
    unans_count = sum(1 for r in completed if r.expected_behavior == "unanswerable")
    partial_count = sum(1 for r in completed if r.query_type == "partial_support")

    return LLMAggregateScores(
        total_queries=total,
        completed_queries=n_comp,
        mean_overall_score=round(mean_overall, 2),
        mean_correctness=round(mean_corr, 2),
        mean_completeness=round(mean_comp, 2),
        mean_faithfulness=round(mean_faith, 2),
        mean_refusal_quality=round(mean_refusal, 2) if mean_refusal is not None else None,
        mean_partial_support_quality=round(mean_partial, 2) if mean_partial is not None else None,
        status_marker_compliance_rate=round(compliance_rate, 4),
        mean_latency_ms=round(mean_lat, 2),
        total_prompt_tokens=sum(p_tokens) if p_tokens else None,
        total_completion_tokens=sum(c_tokens) if c_tokens else None,
        total_tokens=sum(t_tokens) if t_tokens else None,
        answerable_count=ans_count,
        unanswerable_count=unans_count,
        partial_support_count=partial_count,
    )

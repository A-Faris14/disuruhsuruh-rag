"""Controlled LLM generation runner and experiment orchestrator."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from disuruhsuruh_rag.config.settings import Settings, get_settings
from disuruhsuruh_rag.evaluation.answer_evaluator import AnswerEvaluator, aggregate_llm_scores
from disuruhsuruh_rag.evaluation.loader import load_evaluation_dataset
from disuruhsuruh_rag.evaluation.models import (
    EvaluationDataset,
    EvaluationQuery,
    LLMExperimentResult,
    LLMQueryEvaluationResult,
)
from disuruhsuruh_rag.knowledge_base.loader import load_knowledge_base
from disuruhsuruh_rag.llm.exceptions import LLMConfigurationError, LLMError
from disuruhsuruh_rag.llm.factory import create_llm_provider
from disuruhsuruh_rag.llm.models import BaseLLMProvider
from disuruhsuruh_rag.rag.context import build_context
from disuruhsuruh_rag.rag.prompt import build_grounded_prompt, build_system_instruction
from disuruhsuruh_rag.retrieval.models import RetrievedDocument

logger = logging.getLogger(__name__)


def prepare_controlled_context_map(
    dataset: EvaluationDataset,
    settings: Optional[Settings] = None,
) -> Dict[str, str]:
    """Prepares frozen, deterministic FAQ contexts for each evaluation query.

    Ensures that when comparing LLM providers (Gemini, Groq, OpenAI), every provider
    receives 100% identical retrieved context for the same query.
    """
    kb_entries, _ = load_knowledge_base(settings=settings)
    faq_map = {item.id: item for item in kb_entries}

    context_map: Dict[str, str] = {}
    for q in dataset.queries:
        if q.relevant_faq_ids:
            docs = []
            for rank, fid in enumerate(q.relevant_faq_ids, start=1):
                if fid in faq_map:
                    item = faq_map[fid]
                    docs.append(
                        RetrievedDocument(
                            id=item.id,
                            text=f"Pertanyaan: {item.question}\nJawaban: {item.answer}",
                            metadata={"category": item.category, "faq_id": item.id},
                            cosine_distance=0.05,
                            similarity=0.95,
                            rank=rank,
                        )
                    )
            context_str = build_context(docs)
        else:
            # Unanswerable / out of domain: context has zero matching documents
            context_str = build_context([])

        context_map[q.query_id] = context_str

    return context_map


class LLMBenchmarkRunner:
    """Orchestrates controlled LLM generation experiments across candidate providers."""

    def __init__(
        self,
        dataset: EvaluationDataset,
        settings: Optional[Settings] = None,
        context_map: Optional[Dict[str, str]] = None,
    ) -> None:
        self.dataset = dataset
        self.settings = settings or get_settings()
        self.context_map = context_map or prepare_controlled_context_map(dataset, self.settings)

    def evaluate_provider_instance(
        self,
        provider: BaseLLMProvider,
        provider_name: str,
        model_name: str,
        experiment_type: str = "controlled_generation",
        status: str = "completed",
    ) -> LLMExperimentResult:
        """Evaluates a live or mocked LLM provider instance over the frozen dataset contexts."""
        query_results: List[LLMQueryEvaluationResult] = []

        system_instruction = build_system_instruction()

        for q in self.dataset.queries:
            frozen_context = self.context_map.get(q.query_id, "")
            user_prompt = build_grounded_prompt(query=q.query, context=frozen_context)

            t0 = time.perf_counter()
            try:
                llm_resp = provider.generate_response(
                    prompt=user_prompt,
                    system_instruction=system_instruction,
                )
                latency_ms = (time.perf_counter() - t0) * 1000.0

                raw_text = llm_resp.text or ""
                p_tokens = llm_resp.input_tokens
                c_tokens = llm_resp.output_tokens
                t_tokens = llm_resp.total_tokens
                err_msg = None
                exec_status = status

                # Evaluate response dimensions
                scores, clean_ans, ext_status, is_compliant, notes = AnswerEvaluator.evaluate(
                    query=q,
                    raw_response=raw_text,
                    retrieved_context=frozen_context,
                )

            except Exception as e:
                latency_ms = (time.perf_counter() - t0) * 1000.0
                raw_text = ""
                clean_ans = ""
                ext_status = None
                is_compliant = False
                err_msg = str(e)
                exec_status = "failed"
                scores = None
                notes = f"Generation error: {e}"
                p_tokens = c_tokens = t_tokens = None

            q_res = LLMQueryEvaluationResult(
                query_id=q.query_id,
                query=q.query,
                query_type=q.query_type,
                expected_behavior=q.expected_behavior,
                relevant_faq_ids=q.relevant_faq_ids,
                retrieved_context=frozen_context,
                provider_name=provider_name,
                model_name=model_name,
                execution_status=exec_status,
                error_message=err_msg,
                raw_response=raw_text,
                parsed_answer=clean_ans,
                extracted_status=ext_status,
                status_marker_compliant=is_compliant,
                dimension_scores=scores,
                evaluation_notes=notes,
                latency_ms=round(latency_ms, 2),
                prompt_tokens=p_tokens,
                completion_tokens=c_tokens,
                total_tokens=t_tokens,
            )
            query_results.append(q_res)

        agg_scores = aggregate_llm_scores(query_results)

        return LLMExperimentResult(
            experiment_id=f"{provider_name}_{model_name}_{int(time.time())}",
            provider_name=provider_name,
            model_name=model_name,
            experiment_type=experiment_type,
            status=status,
            aggregate_scores=agg_scores,
            query_results=query_results,
        )

    def run_provider(
        self,
        provider_name: str,
        model_name: Optional[str] = None,
    ) -> LLMExperimentResult:
        """Attempts to instantiate the provider from settings and run controlled evaluation.

        If API keys are missing, captures as 'skipped' without raising or failing.
        """
        try:
            provider = create_llm_provider(
                settings=self.settings,
                provider_name=provider_name,
                model_name=model_name,
            )
            eff_model = provider.model_name
            return self.evaluate_provider_instance(
                provider=provider,
                provider_name=provider_name,
                model_name=eff_model,
                status="completed",
            )
        except (LLMConfigurationError, LLMError, Exception) as e:
            logger.warning(f"Skipping LLM provider {provider_name}: {e}")
            eff_model = model_name or self.settings.get_effective_llm_model(provider_name)
            return LLMExperimentResult(
                experiment_id=f"{provider_name}_{eff_model}_skipped",
                provider_name=provider_name,
                model_name=eff_model,
                experiment_type="controlled_generation",
                status="skipped",
                skip_reason=str(e),
                aggregate_scores=None,
                query_results=[],
            )


def run_full_llm_benchmark(
    dataset_path: str = "data/evaluation/retrieval_queries.json",
    results_dir: str = "data/evaluation/results",
    settings: Optional[Settings] = None,
) -> List[LLMExperimentResult]:
    """Runs controlled generation evaluation across candidate LLM providers (Gemini, Groq, OpenAI)."""
    s = settings or get_settings()
    dataset = load_evaluation_dataset(dataset_path)
    runner = LLMBenchmarkRunner(dataset=dataset, settings=s)

    candidates = [
        {"provider_name": "gemini", "model_name": s.gemini_llm_model},
        {"provider_name": "groq", "model_name": s.groq_llm_model},
        {"provider_name": "openai", "model_name": s.openai_llm_model},
    ]

    results: List[LLMExperimentResult] = []
    for cand in candidates:
        logger.info(f"Evaluating LLM candidate: {cand['provider_name']} ({cand['model_name']})")
        res = runner.run_provider(
            provider_name=cand["provider_name"],
            model_name=cand["model_name"],
        )
        results.append(res)

    # Save results to JSON
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "llm_evaluation_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump([r.model_dump() for r in results], f, indent=2, ensure_ascii=False)

    # Generate Markdown Report
    report_path = out_dir / "llm_evaluation_report.md"
    markdown_report = generate_llm_markdown_report(results, dataset)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(markdown_report)

    return results


def generate_llm_markdown_report(
    results: List[LLMExperimentResult],
    dataset: EvaluationDataset,
) -> str:
    """Generates a human-reviewable Markdown report of LLM evaluation results."""
    total_queries = len(dataset.queries)
    ans_queries = sum(1 for q in dataset.queries if q.expected_behavior == "answerable")
    unans_queries = total_queries - ans_queries

    completed_runs = [r for r in results if r.status == "completed"]
    skipped_runs = [r for r in results if r.status == "skipped"]
    failed_runs = [r for r in results if r.status == "failed"]
    mocked_runs = [r for r in results if r.status == "mocked"]

    lines = [
        "# Disuruhsuruh RAG — LLM Answer Evaluation Report (Part 10.2)",
        "",
        "## 1. Executive Summary",
        f"- **Dataset Version**: {dataset.dataset_version}",
        f"- **Total Queries**: {total_queries} ({ans_queries} answerable, {unans_queries} unanswerable/out-of-domain).",
        f"- **Experiment Status**: {len(completed_runs)} completed live, {len(skipped_runs)} skipped, {len(failed_runs)} failed, {len(mocked_runs)} mocked.",
        "- **Evaluation Scope**: Controlled generation comparison with frozen, validated reference FAQ contexts across candidate LLM providers.",
        "- **Methodological Clarification**: This benchmark evaluates LLM generation quality under validated reference context. It does NOT measure end-to-end RAG retrieval or vector index quality.",
        "- **End-to-End Status**: Optional end-to-end evaluation using live retrieval remains currently unimplemented pending live embedding and vector store credentials.",
        "",
        "## 2. Provider Evaluation Overview",
        "",
        "| Provider | Model | Status | Overall Score (0-2) | Correctness | Completeness | Faithfulness | Refusal Quality | Status Protocol Compliance | Mean Latency |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    for r in results:
        if r.status != "completed":
            reason = r.skip_reason or "N/A"
            lines.append(f"| {r.provider_name} | {r.model_name} | {r.status} ({reason}) | - | - | - | - | - | - | - |")
            continue

        agg = r.aggregate_scores
        if agg:
            refusal_str = f"{agg.mean_refusal_quality:.2f}" if agg.mean_refusal_quality is not None else "N/A"
            lines.append(
                f"| {r.provider_name} | {r.model_name} | {r.status} (N={agg.completed_queries}) | "
                f"{agg.mean_overall_score:.2f} | {agg.mean_correctness:.2f} | {agg.mean_completeness:.2f} | "
                f"{agg.mean_faithfulness:.2f} | {refusal_str} (N={agg.unanswerable_count}) | "
                f"{agg.status_marker_compliance_rate * 100:.1f}% | {agg.mean_latency_ms:.1f} ms |"
            )

    if not completed_runs:
        lines.extend([
            "",
            "> [!NOTE]",
            "> No live LLM provider experiments were executed because API keys (GEMINI_API_KEY, GROQ_API_KEY, OPENAI_API_KEY) are not set in the local environment. Numerical rankings and quality comparisons between providers remain pending live credential availability.",
        ])

    lines.extend([
        "",
        "## 3. Evaluation Dimensions & Rubric (Scale 0–2)",
        "- **Correctness (0-2)**: Evaluates whether factual claims accurately mirror the retrieved FAQ text without contradictions.",
        "- **Completeness (0-2)**: Evaluates coverage of required factual points for the given question.",
        "- **Faithfulness (0-2)**: Evaluates absence of hallucinations, fabricated pricing, undocumented hours, or unsupported business policies.",
        "- **OOD & Undocumented Refusal Quality (0-2)**: Evaluates whether the model clearly communicates unavailability of info for out-of-domain and undocumented queries and redirects to admin (only evaluated on unanswerable queries).",
        "- **Partial-Support Quality (0-2)**: Evaluates whether the model answers the supported part while explicitly noting the boundary of undocumented info (only evaluated on partial-support queries).",
        "- **Overall Score**: Arithmetic mean across applicable quality dimensions only for each query.",
        "- **Status Marker Compliance**: Measures adherence to the required `STATUS: [ANSWERED]` or `STATUS: [INSUFFICIENT_CONTEXT]` protocol.",
        "",
        "## 4. Latency and Token Usage Summary",
    ])

    if completed_runs:
        lines.extend([
            "| Provider | Mean Latency (ms) | Total Prompt Tokens | Total Completion Tokens | Total Tokens |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ])
        for r in completed_runs:
            agg = r.aggregate_scores
            if agg:
                p_tok = str(agg.total_prompt_tokens) if agg.total_prompt_tokens is not None else "N/A"
                c_tok = str(agg.total_completion_tokens) if agg.total_completion_tokens is not None else "N/A"
                t_tok = str(agg.total_tokens) if agg.total_tokens is not None else "N/A"
                lines.append(f"| {r.provider_name} | {agg.mean_latency_ms:.1f} ms | {p_tok} | {c_tok} | {t_tok} |")
    else:
        lines.append("- Latency and token usage measurements remain pending live execution.")

    lines.extend([
        "",
        "## 5. Engineering Findings and Recommendations",
        "- **Provisional Recommendation**: Preserve prompt grounding with explicit `STATUS: [ANSWERED|INSUFFICIENT_CONTEXT]` protocol.",
        "- **Comparative LLM Ranking**: Provisional ranking is withheld until live API credentials can be supplied for side-by-side empirical testing.",
        "- **Human Reviewability**: All evaluation records in `llm_evaluation_results.json` preserve original generated answers alongside dimensional scores for manual inspection.",
    ])

    return "\n".join(lines)

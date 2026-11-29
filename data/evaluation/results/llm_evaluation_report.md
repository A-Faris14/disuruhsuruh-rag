# Disuruhsuruh RAG — LLM Answer Evaluation Report (Part 10.2)

## 1. Executive Summary
- **Dataset Version**: 1.1
- **Total Queries**: 40 (32 answerable, 8 unanswerable/out-of-domain).
- **Experiment Status**: 0 completed live, 3 skipped, 0 failed, 0 mocked.
- **Evaluation Scope**: Controlled generation comparison with frozen, validated reference FAQ contexts across candidate LLM providers.
- **Methodological Clarification**: This benchmark evaluates LLM generation quality under validated reference context. It does NOT measure end-to-end RAG retrieval or vector index quality.
- **End-to-End Status**: Optional end-to-end evaluation using live retrieval remains currently unimplemented pending live embedding and vector store credentials.

## 2. Provider Evaluation Overview

| Provider | Model | Status | Overall Score (0-2) | Correctness | Completeness | Faithfulness | Refusal Quality | Status Protocol Compliance | Mean Latency |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| gemini | gemini-2.5-flash | skipped (Gemini API key is missing. Set GEMINI_API_KEY environment variable.) | - | - | - | - | - | - | - |
| groq | llama-3.3-70b-versatile | skipped (Groq API key is missing. Set GROQ_API_KEY environment variable.) | - | - | - | - | - | - | - |
| openai | gpt-4o-mini | skipped (OpenAI API key is missing. Set OPENAI_API_KEY environment variable.) | - | - | - | - | - | - | - |

> [!NOTE]
> No live LLM provider experiments were executed because API keys (GEMINI_API_KEY, GROQ_API_KEY, OPENAI_API_KEY) are not set in the local environment. Numerical rankings and quality comparisons between providers remain pending live credential availability.

## 3. Evaluation Dimensions & Rubric (Scale 0–2)
- **Correctness (0-2)**: Evaluates whether factual claims accurately mirror the retrieved FAQ text without contradictions.
- **Completeness (0-2)**: Evaluates coverage of required factual points for the given question.
- **Faithfulness (0-2)**: Evaluates absence of hallucinations, fabricated pricing, undocumented hours, or unsupported business policies.
- **OOD & Undocumented Refusal Quality (0-2)**: Evaluates whether the model clearly communicates unavailability of info for out-of-domain and undocumented queries and redirects to admin (only evaluated on unanswerable queries).
- **Partial-Support Quality (0-2)**: Evaluates whether the model answers the supported part while explicitly noting the boundary of undocumented info (only evaluated on partial-support queries).
- **Overall Score**: Arithmetic mean across applicable quality dimensions only for each query.
- **Status Marker Compliance**: Measures adherence to the required `STATUS: [ANSWERED]` or `STATUS: [INSUFFICIENT_CONTEXT]` protocol.

## 4. Latency and Token Usage Summary
- Latency and token usage measurements remain pending live execution.

## 5. Engineering Findings and Recommendations
- **Provisional Recommendation**: Preserve prompt grounding with explicit `STATUS: [ANSWERED|INSUFFICIENT_CONTEXT]` protocol.
- **Comparative LLM Ranking**: Provisional ranking is withheld until live API credentials can be supplied for side-by-side empirical testing.
- **Human Reviewability**: All evaluation records in `llm_evaluation_results.json` preserve original generated answers alongside dimensional scores for manual inspection.
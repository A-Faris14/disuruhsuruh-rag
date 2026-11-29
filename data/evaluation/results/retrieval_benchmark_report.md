# Disuruhsuruh RAG — Retrieval Benchmark Report (Part 10.1)

## 1. Executive Summary
- **Dataset Version**: 1.1
- **Dataset Size**: 40 queries (32 answerable, 8 unanswerable/out-of-domain).
- **Execution Status**: 0 completed, 3 skipped, 0 failed.
- **Evaluation Objective**: Provide a reproducible framework to measure dense retrieval quality, evaluate Top-K sensitivity (K=1, 3, 5), and analyze similarity thresholds.

## 2. Embedding Provider Comparison

| Provider | Model | Status | Recall@1 | Recall@3 | Recall@5 | Prec@1 | Prec@3 | Prec@5 | MRR@3 | Mean Latency |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| gemini | gemini-embedding-001 | skipped (Gemini API key is missing. Set GEMINI_API_KEY environment variable.) | - | - | - | - | - | - | - | - |
| openai | text-embedding-3-small | skipped (OpenAI API key is missing. Set OPENAI_API_KEY environment variable.) | - | - | - | - | - | - | - | - |
| bge-m3 | BAAI/bge-m3 | skipped (Indexing/Chroma preparation failed: Indexing interrupted at 0/9: Optional local embedding dependencies are not installed. Install them via: pip install sentence-transformers torch or pip install ".[local-embeddings]") | - | - | - | - | - | - | - | - |

> [!NOTE]
> No live experiments have been executed due to missing API keys or local embedding dependencies. Numerical rankings and performance comparisons between providers remain pending until live credentials or model weights are available.

## 3. Top-K Trade-off Analysis
- **Theoretical Expectation**: As K increases from 1 to 5, Recall is expected to increase (capturing multi-topic queries such as Q027 and Q028) while Precision@K decreases because K is the fixed denominator.
- **Provisional Engineering Recommendation**: Maintain `top_k=3` as the production baseline until empirical cross-provider benchmark data is collected.

## 4. Out-of-Domain & Unanswerable Query Behavior
- Dense retrieval in vector space always retrieves the nearest vectors even for completely unanswerable queries. Empirical score distributions remain pending live benchmark execution.

## 5. Exploratory Similarity Threshold Analysis
- Empirical threshold sensitivity table is omitted because live benchmark runs have not yet been executed.

## 6. Recommendations
- **Provisional Recommendation**: Preserve production default `retrieval_similarity_threshold=None` and `top_k=3`.
- Grounded prompting in Part 8 handles unanswerable queries at the generation layer; threshold filtering should only be introduced if empirical distribution data demonstrates reliable separation without false negatives.
- Provider ranking remains pending until live experiments are executed with authenticated API keys or local sentence-transformer models.
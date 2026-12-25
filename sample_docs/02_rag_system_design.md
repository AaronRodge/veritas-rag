# Retrieval-Augmented Generation (RAG) Engineering Guide

## 1. Why Structure-Aware Chunking Matters
Naive fixed-character splitting frequently cuts through code blocks, tables, or mid-sentence claims, destroying retrieval quality before embeddings even run.

- Structure-aware recursive chunking splits along semantic hierarchy boundaries first: Markdown headings (`##`, `###`), double-newline paragraphs, single lines, and sentence boundaries.
- Our default production configuration uses a **520-character chunk window** with a **90-character sliding overlap** (~17% overlap) so facts crossing boundaries stay intact while preserving tight semantic density.
- Every chunk stores provenance metadata: `doc_id`, `filename`, `page`, `chunk_index`, and character offsets for verifiable inline citations.

## 2. Hybrid Retrieval: BM25 + Dense Vectors + Reciprocal Rank Fusion
Pure dense vector search excels at conceptual paraphrases ("how do we stop bad deployments?") but often misses exact identifiers, error codes, acronyms, or version numbers. Conversely, sparse lexical search (**Okapi BM25** with `k1 = 1.5` and `b = 0.75`) nails exact technical tokens but misses synonyms.

- **Hybrid Retrieval** runs both Okapi BM25 and L2-normalized dense cosine vector retrieval independently, then merges their ranked lists using **Reciprocal Rank Fusion (RRF)**: `score(d) = w_dense / (k + rank_dense) + w_bm25 / (k + rank_bm25)` with constant **`k = 60`**.
- Using `k = 60` dampens single-retriever outliers so documents ranked consistently high by both keyword and semantic retrievers rise reliably to Rank 1.

## 3. Citation Grounding & Abstention Guardrails
Hallucinations happen when an LLM tries to answer questions not supported by retrieved context.

- Every generated claim must attach an inline bracket citation (`[1]`, `[2]`) traceable to an exact retrieved chunk ID and page number.
- An **abstention guardrail** inspects the calibrated retrieval confidence score before generation; when top confidence drops below the safety threshold (`min_confidence = 0.16`), the system explicitly refuses to guess and returns an "Insufficient grounded evidence" response.

## 4. Offline Evaluation Metrics
We evaluate RAG changes quantitatively before deployment using a golden benchmark containing both answerable questions and out-of-scope hallucination traps:

- **Recall@K (Recall@1 and Recall@3):** Percentage of answerable queries where the gold source chunk appears inside the top K retrieved results.
- **Mean Reciprocal Rank (MRR):** Average of `1 / rank` of the first correct retrieved chunk, rewarding systems that place ground truth at position 1.
- **Abstention Accuracy:** Percentage of unanswerable out-of-scope traps cleanly refused without hallucinating, combined with non-abstention on valid in-scope queries.

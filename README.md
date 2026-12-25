# VeritasRAG — Hybrid RAG Engine & Evaluation Studio

<p align="center">
  <img src="./assets/architecture.svg" alt="VeritasRAG Hybrid Retrieval Architecture" width="100%" />
</p>

<p align="center">
  <a href="https://veritas-rag-two.vercel.app/"><img src="https://img.shields.io/badge/LIVE_DEMO-veritas--rag--two.vercel.app-0b0d10?style=for-the-badge&labelColor=c8a96b" alt="Open Live Demo" /></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-14171b?style=flat-square&logo=python&logoColor=c8a96b" alt="Python" />
  <img src="https://img.shields.io/badge/FastAPI-0.115+-14171b?style=flat-square&logo=fastapi&logoColor=c8a96b" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Pydantic-v2-14171b?style=flat-square&logo=pydantic&logoColor=c8a96b" alt="Pydantic" />
  <img src="https://img.shields.io/badge/Hybrid_Search-BM25_%2B_Dense_%2B_RRF-14171b?style=flat-square&labelColor=c8a96b" alt="Hybrid Search" />
  <img src="https://img.shields.io/badge/Eval-Recall%40K_%2B_MRR_%2B_Abstention-14171b?style=flat-square&labelColor=285df5" alt="Eval" />
</p>

**VeritasRAG** is a transparent, production-style **Retrieval-Augmented Generation (RAG)** engine built from first principles in **Python, FastAPI, NumPy, and scikit-learn**—without hiding retrieval, chunking, or grounding behind black-box wrappers.

It runs **100% locally with zero API keys required** (for instant offline demos and deterministic tests) while optionally supporting **Bring-Your-Own-Key (BYOK) OpenAI (`text-embedding-3-small` + `gpt-4o-mini`)** and **Gemini (`text-embedding-004` + `gemini-2.5-flash`)** neural embeddings and synthesis in memory.

---

## Interactive RAG Studio Preview

<p align="center">
  <img src="./assets/demo-studio.png" alt="VeritasRAG Interactive Studio — Hybrid Retrieval X-Ray and Inline Citations" width="100%" />
</p>

## Verified Benchmark Results (`eval/benchmark.json` · 10 Cases)

Evaluated across 8 multi-document technical queries and 2 out-of-scope hallucination traps (`chunk_size=520`, `chunk_overlap=90`, `min_confidence=0.16`):

| Retrieval Mode | Recall@1 | Recall@3 | MRR | Abstention Accuracy | Grounding Score | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hybrid (BM25 + Dense RRF)** | **100.0%** | **100.0%** | **1.000** | **100.0%** | **100.0%** | **~0.42 ms** |
| Dense Vector Only (LSA Cosine) | 100.0% | 100.0% | 1.000 | 100.0% | 100.0% | ~0.36 ms |
| Sparse BM25 Only | 100.0% | 100.0% | 1.000 | 100.0% | 100.0% | ~0.40 ms |

---

## Key Engineering Features

- **Structure-Aware Recursive Chunking (`app/chunking.py`)**
  - Splits along semantic boundaries (`##` headings → paragraphs → lines → sentences) with configurable sliding-window overlap and full provenance metadata (`doc_id`, `filename`, `page`, `char_start`, `char_end`, token estimate).
  - Live re-indexing endpoint (`POST /api/reindex`) to inspect chunking tradeoffs in real time.
- **True Hybrid Retrieval (`app/retriever.py`)**
  - **Sparse Retriever:** Pure Python/NumPy **Okapi BM25** (`k1 = 1.5`, `b = 0.75`) for exact identifiers, error codes, SLAs, and acronyms.
  - **Dense Retriever:** L2-normalized dense cosine vector similarity (local TF-IDF + TruncatedSVD LSA embeddings by default, or OpenAI / Gemini neural embeddings via BYOK).
  - **Reciprocal Rank Fusion (RRF):** Merges dense and lexical rankings using `score(d) = w_dense / (60 + rank_dense) + w_bm25 / (60 + rank_bm25)` with live side-by-side comparison (`hybrid` vs `dense` vs `bm25`).
- **Inline Citations & Hallucination Abstention Guardrail (`app/generator.py`)**
  - Attaches verifiable `[1]`, `[2]` citations linked directly to source chunk IDs and page numbers.
  - Calibrated pre-generation **abstention guardrail** explicitly refuses out-of-scope questions when top retrieval confidence drops below `min_confidence` instead of fabricating answers.
  - Computes **Grounding Score** and per-stage latency telemetry (`retrieval_ms`, `synthesis_ms`, `total_ms`).
- **Automated Evaluation Suite (`app/evaluator.py` + `eval/benchmark.json`)**
  - Benchmarks retrieval and hallucination safety across 10 test cases (8 multi-document technical questions + 2 out-of-scope hallucination traps) reporting **Recall@1, Recall@3, MRR, Abstention Accuracy, Grounding Score, and Latency**.
- **Interactive RAG Studio UI (`static/index.html`)**
  - Drag-and-drop **PDF / Markdown / TXT** upload, live chunking sliders, clickable inline citations, **Retrieval X-Ray** score breakdown, and 1-click live benchmark runner.

---

## Quick Start (Local Demo in 30 Seconds)

```bash
git clone https://github.com/AaronRodge/veritas-rag.git
cd veritas-rag
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run automated pytest suite
pytest -v

# Start interactive RAG Studio at http://127.0.0.1:8000
uvicorn app.main:app --reload
```

Open **http://127.0.0.1:8000** — three sample technical engineering documents are pre-indexed automatically so you can test Hybrid RRF retrieval, hallucination abstention, PDF uploads, and the Eval Suite immediately.

---

## API Reference

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Index health, document/chunk counts, active chunk window |
| `GET` | `/api/documents` | List indexed documents and chunk counts |
| `POST` | `/api/ingest/file` | Upload & index a `.pdf`, `.md`, or `.txt` file |
| `POST` | `/api/ingest/text` | Index raw text/markdown directly |
| `POST` | `/api/reindex` | Re-chunk and rebuild BM25 + dense indices with new `chunk_size` / `chunk_overlap` |
| `POST` | `/api/query` | Run Hybrid / Dense / BM25 retrieval + grounded citation synthesis + guardrail |
| `GET` | `/api/eval?mode=hybrid` | Run the 10-case benchmark and return `Recall@1`, `Recall@3`, `MRR`, and `Abstention Accuracy` |

---

## Project Structure

```text
veritas-rag/
├── app/
│   ├── main.py          # FastAPI routes & RAGStore lifecycle
│   ├── chunking.py      # PDF/MD extraction + structure-aware recursive chunker
│   ├── retriever.py     # Okapi BM25 + Dense Vector Cosine + Reciprocal Rank Fusion (RRF)
│   ├── generator.py     # Grounded citation synthesizer + abstention guardrail + BYOK LLM client
│   ├── evaluator.py     # Automated Recall@K, MRR & abstention benchmark runner
│   └── schemas.py       # Pydantic v2 request/response contracts
├── static/index.html    # Interactive RAG Studio UI (Retrieval X-Ray + Live Eval)
├── sample_docs/         # Pre-loaded MLOps, RAG Design & Data Governance engineering docs
├── eval/benchmark.json  # 10 golden QA & hallucination-trap test cases
├── tests/test_rag.py    # Pytest unit & FastAPI integration test suite
└── api/index.py         # Vercel Python serverless entrypoint
```

---

Built by **[Aaron Rodge Silva](https://aaron-rodge-portfolio.vercel.app/)** · AI & Machine Learning Engineer

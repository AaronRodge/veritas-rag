from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.chunking import chunk_pages, extract_pages_from_text
from app.generator import resolve_llm_provider
from app.main import app, store

client = TestClient(app)


def test_health_and_sample_docs_loaded() -> None:
    store.load_sample_docs()
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["documents"] >= 3
    assert body["chunks"] >= 9
    assert "llm_configured" in body
    assert "default_provider" in body


def test_structure_aware_chunking_preserves_overlap() -> None:
    sample = "## Heading One\n" + ("Sentence one about pipelines. " * 25) + "\n\n## Heading Two\n" + ("Sentence two about RRF. " * 25)
    pages = extract_pages_from_text(sample)
    chunks = chunk_pages("doc1", "test.md", pages, chunk_size=300, chunk_overlap=60)
    assert len(chunks) >= 3
    assert all(c.filename == "test.md" for c in chunks)
    assert all(c.token_estimate > 0 for c in chunks)


def test_hybrid_query_returns_grounded_citations() -> None:
    store.load_sample_docs()
    resp = client.post(
        "/api/query",
        json={"query": "What is the P95 latency SLA for production inference?", "mode": "hybrid", "top_k": 4, "provider": "local"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["abstained"] is False
    assert "[1]" in data["answer"]
    assert data["grounding_score"] >= 0.8
    assert data["citations"][0]["filename"] == "01_mlops_architecture.md"
    assert "350" in data["citations"][0]["text"]


def test_abstention_guardrail_blocks_hallucination() -> None:
    store.load_sample_docs()
    resp = client.post(
        "/api/query",
        json={"query": "Which football club won the 2026 Champions League penalty shootout?", "mode": "hybrid", "provider": "local"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["abstained"] is True
    assert "insufficient grounded evidence" in data["answer"].lower()
    assert data["abstention_reason"] is not None


def test_rating_number_only_and_followup_why() -> None:
    store.load_sample_docs()
    ingest = client.post(
        "/api/ingest/text",
        json={
            "filename": "acme_handbook.md",
            "content": (
                "# Northstar AI Platform Handbook\n\n"
                "## 1. Service Architecture\n"
                "Northstar Cloud runs across us-east-1 and ap-southeast-1 with 99.95% uptime SLA.\n\n"
                "## 2. Error Codes\n"
                "- ERR_VEC_503: Triggered when p99 ANN query latency exceeds 1,200 milliseconds.\n"
                "- ERR_AUTH_401: Triggered on expired JWT tokens.\n"
            ),
        },
    )
    assert ingest.status_code == 200
    doc_id = ingest.json()["doc_id"]

    # Exact user prompt (with typo "numnber") must NOT match "10% canary" or "error rate"
    rate_resp = client.post(
        "/api/query",
        json={
            "query": "how would you rate the document from 1-10? just give me the numnber",
            "provider": "local",
        },
    )
    assert rate_resp.status_code == 200
    rdata = rate_resp.json()
    assert rdata["abstained"] is False
    assert rdata["intent"] == "evaluate_doc"
    assert "/ 10" in rdata["answer"]
    assert "canary" not in rdata["answer"].lower()
    assert rdata["citations"][0]["filename"] == "acme_handbook.md"

    # Follow-up "why?" uses chat history to return the full cited breakdown
    why_resp = client.post(
        "/api/query",
        json={
            "query": "why?",
            "provider": "local",
            "history": [
                {"role": "user", "content": "how would you rate the document from 1-10? just give me the numnber"},
                {"role": "assistant", "content": rdata["answer"]},
            ],
        },
    )
    assert why_resp.status_code == 200
    wdata = why_resp.json()
    assert wdata["intent"] == "evaluate_doc"
    assert "What it does well" in wdata["answer"]
    assert "How to make it stronger" in wdata["answer"]

    client.delete(f"/api/documents/{doc_id}")


def test_document_summary_and_general_chat() -> None:
    store.load_sample_docs()
    sum_resp = client.post(
        "/api/query",
        json={"query": "Summarize this document and give me key takeaways", "provider": "local"},
    )
    assert sum_resp.status_code == 200
    sdata = sum_resp.json()
    assert sdata["abstained"] is False
    assert sdata["intent"] == "summarize_doc"
    assert "[1]" in sdata["answer"]

    hi_resp = client.post("/api/query", json={"query": "hello", "provider": "local"})
    assert hi_resp.status_code == 200
    hdata = hi_resp.json()
    assert hdata["abstained"] is False
    assert hdata["intent"] == "general_chat"


def test_custom_text_ingestion_ephemeral_rehydration_and_cleanup() -> None:
    store.load_sample_docs()
    ingest = client.post(
        "/api/ingest/text",
        json={
            "filename": "custom_onboarding_spec.md",
            "content": "## Deployment Runbook\nOur internal Neptune service runs on port 9443 with mandatory mTLS rotation every 14 days.",
        },
    )
    assert ingest.status_code == 200
    doc = ingest.json()
    doc_id = doc["doc_id"]
    assert doc["extracted_pages"] is not None

    # Simulate serverless cold start wiping uploaded doc, then query with ephemeral_docs
    client.delete(f"/api/documents/{doc_id}")
    query = client.post(
        "/api/query",
        json={
            "query": "What port does the Neptune service use and how often does mTLS rotate?",
            "mode": "hybrid",
            "provider": "local",
            "ephemeral_docs": [
                {
                    "doc_id": doc_id,
                    "filename": doc["filename"],
                    "pages": doc["extracted_pages"],
                    "source_type": "upload",
                }
            ],
        },
    )
    assert query.status_code == 200
    qdata = query.json()
    assert qdata["abstained"] is False
    assert qdata["citations"][0]["filename"] == "custom_onboarding_spec.md"
    assert "9443" in qdata["citations"][0]["text"]

    deleted = client.delete(f"/api/documents/{doc_id}")
    assert deleted.status_code == 200


def test_provider_auto_detection_by_key_prefix() -> None:
    p_gem, k_gem, _ = resolve_llm_provider("auto", "AIzaFakeKey123")
    assert p_gem == "gemini" and k_gem == "AIzaFakeKey123"
    p_oai, k_oai, _ = resolve_llm_provider("auto", "sk-FakeKey123")
    assert p_oai == "openai" and k_oai == "sk-FakeKey123"
    p_loc, k_loc, _ = resolve_llm_provider("local", "AIzaFakeKey123")
    assert p_loc == "local" and k_loc is None


def test_resume_natural_language_synonym_qa() -> None:
    store.load_sample_docs()
    cv_text = (
        "AARON RODGE SILVA\n"
        "AI & Machine Learning Engineer | Metro Manila, PH | saaronrodge@gmail.com | +63 977 389 6040\n\n"
        "CORE TECHNICAL SKILLS\n"
        "Python, SQL, pandas, NumPy, scikit-learn, FastAPI, React, Vercel, Git\n\n"
        "ENGINEERING EXPERIENCE\n"
        "FlyRank AI · Remote · Southeast Asia Jun 2026 – Dec 2026\n"
        "Machine Learning Intern Sep 2026 – Dec 2026\n"
        "Built Python data preprocessing and structured SQL pipelines.\n\n"
        "EDUCATION\n"
        "FEU Institute of Technology\n"
        "B.S. in Computer Science — Specialization in Data Science\n"
        "Expected Graduation: 2027\n"
        "Full Academic Scholarship Recipient (2026)\n"
    )
    ingest = client.post(
        "/api/ingest/text",
        json={"filename": "Aaron Rodge Silva -CV.pdf", "content": cv_text},
    )
    assert ingest.status_code == 200
    doc_id = ingest.json()["doc_id"]

    # Natural phrasing with typo/tense mismatch ("where did aaron studied") must find FEU Institute of Technology, NOT the header
    edu_resp = client.post(
        "/api/query",
        json={"query": "where did aaron studied", "doc_ids": [doc_id], "provider": "local"},
    ).json()
    assert edu_resp["abstained"] is False
    assert "FEU Institute of Technology" in edu_resp["answer"]

    work_resp = client.post(
        "/api/query",
        json={"query": "where did aaron work?", "doc_ids": [doc_id], "provider": "local"},
    ).json()
    assert work_resp["abstained"] is False
    assert "FlyRank AI" in work_resp["answer"]

    skills_resp = client.post(
        "/api/query",
        json={"query": "what are his skills?", "doc_ids": [doc_id], "provider": "local"},
    ).json()
    assert skills_resp["abstained"] is False
    assert "Python" in skills_resp["answer"]

    pizza_resp = client.post(
        "/api/query",
        json={"query": "what is aaron's favorite pizza topping?", "doc_ids": [doc_id], "provider": "local"},
    ).json()
    assert pizza_resp["abstained"] is True

    # Typo rescue + Yes/No verification (both positive and negative) + Profile/Fit
    yes_resp = client.post(
        "/api/query",
        json={"query": "does aaron know pythn and sql?", "doc_ids": [doc_id], "provider": "local"},
    ).json()
    assert yes_resp["intent"] == "yes_no_check"
    assert yes_resp["answer"].startswith("**Yes**")
    assert "python" in yes_resp["answer"].lower()

    no_resp = client.post(
        "/api/query",
        json={"query": "does aaron know rust?", "doc_ids": [doc_id], "provider": "local"},
    ).json()
    assert no_resp["intent"] == "yes_no_check"
    assert no_resp["answer"].startswith("**No**")

    fit_resp = client.post(
        "/api/query",
        json={"query": "is aaron a good fit for an AI Engineer role?", "doc_ids": [doc_id], "provider": "local"},
    ).json()
    assert fit_resp["intent"] == "profile_fit"
    assert "AI Engineer" in fit_resp["answer"]
    assert "FlyRank" in fit_resp["answer"]

    client.delete(f"/api/documents/{doc_id}")


def test_eval_benchmark_metrics() -> None:
    store.load_sample_docs()
    resp = client.get("/api/eval?mode=hybrid")
    assert resp.status_code == 200
    report = resp.json()
    assert report["total_cases"] == 10
    assert report["recall_at_1"] == 1.0
    assert report["recall_at_3"] == 1.0
    assert report["mrr"] == 1.0
    assert report["abstention_accuracy"] == 1.0

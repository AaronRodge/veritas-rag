from __future__ import annotations

from fastapi.testclient import TestClient

from app.chunking import chunk_pages, extract_pages_from_text
from app.main import app, store

client = TestClient(app)


def test_health_and_sample_docs_loaded() -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["documents"] >= 3
    assert body["chunks"] >= 9


def test_structure_aware_chunking_preserves_overlap() -> None:
    sample = "## Heading One\n" + ("Sentence one about pipelines. " * 25) + "\n\n## Heading Two\n" + ("Sentence two about RRF. " * 25)
    pages = extract_pages_from_text(sample)
    chunks = chunk_pages("doc1", "test.md", pages, chunk_size=300, chunk_overlap=60)
    assert len(chunks) >= 3
    assert all(c.filename == "test.md" for c in chunks)
    assert all(c.token_estimate > 0 for c in chunks)


def test_hybrid_query_returns_grounded_citations() -> None:
    resp = client.post(
        "/api/query",
        json={"query": "What is the P95 latency SLA for production inference?", "mode": "hybrid", "top_k": 4},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["abstained"] is False
    assert "[1]" in data["answer"]
    assert data["grounding_score"] >= 0.8
    assert data["citations"][0]["filename"] == "01_mlops_architecture.md"
    assert "350" in data["citations"][0]["text"]


def test_abstention_guardrail_blocks_hallucination() -> None:
    resp = client.post(
        "/api/query",
        json={"query": "Which football club won the 2026 Champions League penalty shootout?", "mode": "hybrid"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["abstained"] is True
    assert "insufficient grounded evidence" in data["answer"].lower()
    assert data["abstention_reason"] is not None


def test_custom_text_ingestion_and_cleanup() -> None:
    ingest = client.post(
        "/api/ingest/text",
        json={
            "filename": "custom_onboarding_spec.md",
            "content": "## Deployment Runbook\nOur internal Neptune service runs on port 9443 with mandatory mTLS rotation every 14 days.",
        },
    )
    assert ingest.status_code == 200
    doc_id = ingest.json()["doc_id"]

    query = client.post(
        "/api/query",
        json={"query": "What port does the Neptune service use and how often does mTLS rotate?", "mode": "hybrid"},
    )
    assert query.status_code == 200
    qdata = query.json()
    assert qdata["abstained"] is False
    assert qdata["citations"][0]["filename"] == "custom_onboarding_spec.md"
    assert "9443" in qdata["citations"][0]["text"]

    deleted = client.delete(f"/api/documents/{doc_id}")
    assert deleted.status_code == 200


def test_eval_benchmark_metrics() -> None:
    store.load_sample_docs()
    resp = client.get("/api/eval?mode=hybrid")
    assert resp.status_code == 200
    report = resp.json()
    assert report["total_cases"] == 10
    assert report["recall_at_3"] >= 0.9
    assert report["mrr"] >= 0.85
    assert report["abstention_accuracy"] >= 0.9

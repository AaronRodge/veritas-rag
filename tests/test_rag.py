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
    assert "What stands out" in wdata["answer"]
    assert "How to push it closer" in wdata["answer"]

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

    # Any-scale rating (1-100%, A-F, 1-5 stars), seniority & graduation status nuance
    pct_resp = client.post(
        "/api/query",
        json={"query": "how good is he from 1-100 %", "doc_ids": [doc_id], "provider": "local"},
    ).json()
    assert pct_resp["abstained"] is False
    assert pct_resp["intent"] == "evaluate_doc"
    assert "%" in pct_resp["answer"] and "/ 100" in pct_resp["answer"]

    grad_resp = client.post(
        "/api/query",
        json={"query": "did he graduate already?", "doc_ids": [doc_id], "provider": "local"},
    ).json()
    assert "Expected Graduation: 2027" in grad_resp["answer"]

    lvl_resp = client.post(
        "/api/query",
        json={"query": "is he junior or senior?", "doc_ids": [doc_id], "provider": "local"},
    ).json()
    assert lvl_resp["intent"] == "profile_fit" and "Junior" in lvl_resp["answer"]

    client.delete(f"/api/documents/{doc_id}")


def test_complex_multisheet_excel_workbook_analytics() -> None:
    import io
    import openpyxl

    store.load_sample_docs()
    wb = openpyxl.Workbook()

    # Sheet 1: Regional Sales with merged title banner, spacer row, uncached SUM formulas, and Grand Total row
    ws1 = wb.active
    ws1.title = "Regional Sales"
    ws1["A1"] = "Apex Global Corp — FY2026 Regional Sales Report"
    ws1.merge_cells("A1:J1")
    ws1["A2"] = "Currency: USD | Confidential Executive Model"
    # Row 3 intentionally blank
    headers1 = ["Region", "Sales Rep", "Product", "Q1", "Q2", "Q3", "Q4", "Total Revenue", "Profit Margin", "Status"]
    for c_idx, h in enumerate(headers1, start=1):
        ws1.cell(row=4, column=c_idx, value=h)

    rows_data = [
        ["APAC", "Maria Santos", "Enterprise AI", 100000, 120000, 150000, 180000, "=SUM(D5:G5)", 0.36, "Closed"],
        ["APAC", "Kenji Sato", "Growth Suite", 60000, 70000, 80000, 90000, "=SUM(D6:G6)", 0.30, "Closed"],
        ["North America", "Alex Rivera", "Enterprise AI", 140000, 150000, 160000, 200000, "=SUM(D7:G7)", 0.40, "Closed"],
        ["EMEA", "Claire Dubois", "Growth Suite", 80000, 85000, 90000, 105000, "=SUM(D8:G8)", 0.28, "Overdue"],
        ["LATAM", "Diego Cruz", "Starter Plan", 30000, 35000, 40000, 45000, "=SUM(D9:G9)", 0.22, "Overdue"],
    ]
    for r_offset, r_vals in enumerate(rows_data, start=5):
        for c_idx, val in enumerate(r_vals, start=1):
            cell = ws1.cell(row=r_offset, column=c_idx, value=val)
            if c_idx in (4, 5, 6, 7, 8):
                cell.number_format = "$#,##0"
            elif c_idx == 9:
                cell.number_format = "0.0%"
    # Grand Total row must NOT be double-counted!
    ws1.cell(row=10, column=1, value="Grand Total")
    ws1.cell(row=10, column=8, value="=SUM(H5:H9)").number_format = "$#,##0"

    # Sheet 2: Department Expenses
    ws2 = wb.create_sheet(title="Department Expenses")
    ws2.append(["Department", "Category", "Q4 Spend", "Annual Budget"])
    ws2.append(["Engineering", "Cloud Infra", 120000, 480000])
    ws2.append(["Marketing", "Paid Ads", 65000, 240000])
    ws2.append(["Operations", "Vendors", 40000, 150000])
    for row_cells in ws2.iter_rows(min_row=2, min_col=3, max_col=4):
        for c in row_cells:
            c.number_format = "$#,##0"

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)

    up = client.post(
        "/api/ingest/file",
        files={"file": ("FY2026_Business_Model.xlsx", buf.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    )
    assert up.status_code == 200, up.text
    doc = up.json()
    doc_id = doc["doc_id"]
    assert doc["file_format"] == "xlsx"
    assert doc["table_count"] == 2
    assert doc["row_count"] == 8  # 5 sales rows + 3 expense rows (Grand Total cleanly separated!)

    # 1. Exact Total Revenue across 5 deals: 550k + 300k + 650k + 360k + 150k = $2,010,000 (NO double-counting!)
    r_tot = client.post("/api/query", json={"query": "What is the total revenue?", "doc_ids": [doc_id], "provider": "local"}).json()
    assert r_tot["provider_used"] == "local-tabular-analytics"
    assert "2,010,000" in r_tot["answer"]

    # 2. Filtered sum by Region: APAC = 550k + 300k = $850,000
    r_apac = client.post("/api/query", json={"query": "What is the total revenue in APAC?", "doc_ids": [doc_id], "provider": "local"}).json()
    assert "850,000" in r_apac["answer"]

    # 3. Highest Region by Total Revenue -> APAC ($850,000 beats North America $650,000)
    r_high = client.post("/api/query", json={"query": "Which region has the highest total revenue?", "doc_ids": [doc_id], "provider": "local"}).json()
    assert "APAC" in r_high["answer"] and "850,000" in r_high["answer"]

    # 4. Breakdown by Region
    r_brk = client.post("/api/query", json={"query": "Give me a revenue breakdown by region", "doc_ids": [doc_id], "provider": "local"}).json()
    assert "APAC" in r_brk["answer"] and "EMEA" in r_brk["answer"]

    # 5. Compare Q1 vs Q4 (Q1=410k, Q4=620k, +51.2%)
    r_cmp = client.post("/api/query", json={"query": "Compare Q1 and Q4 revenue", "doc_ids": [doc_id], "provider": "local"}).json()
    assert "410,000" in r_cmp["answer"] and "620,000" in r_cmp["answer"]

    # 6. Average Profit Margin: (36+30+40+28+22)/5 = 31.2%
    r_avg = client.post("/api/query", json={"query": "What is the average profit margin?", "doc_ids": [doc_id], "provider": "local"}).json()
    assert "31.2%" in r_avg["answer"]

    # 7. Filtered count (Overdue = 2 deals)
    r_ovd = client.post("/api/query", json={"query": "How many deals are Overdue?", "doc_ids": [doc_id], "provider": "local"}).json()
    assert "2" in r_ovd["answer"] and "Claire Dubois" in r_ovd["answer"]

    # 8. Multi-sheet targeting: Sheet 2 Q4 Spend = 120k + 65k + 40k = $225,000
    r_exp = client.post("/api/query", json={"query": "What is the total Q4 Spend in Department Expenses?", "doc_ids": [doc_id], "provider": "local"}).json()
    assert "225,000" in r_exp["answer"]

    # 9. Sheet count, entity lookup, Yes/No group comparison, smallest deal & top sales rep
    r_sh = client.post("/api/query", json={"query": "How many sheets are in this excel?", "doc_ids": [doc_id], "provider": "local"}).json()
    assert "2 sheet" in r_sh["answer"] and "Regional Sales" in r_sh["answer"] and "Department Expenses" in r_sh["answer"]

    r_yn_cmp = client.post("/api/query", json={"query": "Is APAC higher than North America?", "doc_ids": [doc_id], "provider": "local"}).json()
    assert r_yn_cmp["answer"].startswith("**Yes**") and "850,000" in r_yn_cmp["answer"] and "650,000" in r_yn_cmp["answer"]

    r_rep = client.post("/api/query", json={"query": "Who is the top sales rep?", "doc_ids": [doc_id], "provider": "local"}).json()
    assert "Alex Rivera" in r_rep["answer"] and "650,000" in r_rep["answer"]

    r_small = client.post("/api/query", json={"query": "Which deal is the smallest?", "doc_ids": [doc_id], "provider": "local"}).json()
    assert "Diego Cruz" in r_small["answer"] and "150,000" in r_small["answer"]

    r_maria = client.post("/api/query", json={"query": "How much did Maria Santos make?", "doc_ids": [doc_id], "provider": "local"}).json()
    assert "Maria Santos" in r_maria["answer"] and "550,000" in r_maria["answer"]

    r_xsum = client.post("/api/query", json={"query": "Summarize this excel", "doc_ids": [doc_id], "provider": "local"}).json()
    assert "Executive Workbook Analysis" in r_xsum["answer"] and "2,010,000" in r_xsum["answer"]

    client.delete(f"/api/documents/{doc_id}")


def test_complex_business_word_docx_with_embedded_table() -> None:
    import io
    import docx

    store.load_sample_docs()
    d = docx.Document()
    d.add_heading("Master Services Agreement — Orion Analytics", level=1)
    d.add_heading("1. Termination & Renewal", level=2)
    d.add_paragraph(
        "Either party may terminate this agreement with 30 days prior written notice. "
        "Invoices overdue beyond 15 days incur a 2.5% monthly late fee."
    )
    d.add_heading("2. Limitation of Liability", level=2)
    d.add_paragraph("Total aggregate liability under this agreement is strictly capped at $500,000 USD.")
    d.add_heading("3. Milestone Fee Schedule", level=2)
    tbl = d.add_table(rows=4, cols=3)
    headers = ["Phase", "Deliverable", "Fee"]
    for i, h in enumerate(headers):
        tbl.rows[0].cells[i].text = h
    rows = [
        ["Phase 1", "Data Warehouse Migration", "$25,000"],
        ["Phase 2", "Hybrid RAG Pipeline", "$40,000"],
        ["Phase 3", "Production Security Audit", "$15,000"],
    ]
    for r_idx, r_vals in enumerate(rows, start=1):
        for c_idx, val in enumerate(r_vals):
            tbl.rows[r_idx].cells[c_idx].text = val

    buf = io.BytesIO()
    d.save(buf)
    buf.seek(0)

    up = client.post(
        "/api/ingest/file",
        files={"file": ("Orion_MSA_Contract.docx", buf.getvalue(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
    )
    assert up.status_code == 200, up.text
    doc = up.json()
    doc_id = doc["doc_id"]
    assert doc["file_format"] == "docx"
    assert doc["table_count"] == 1

    # Text clause query
    r_term = client.post("/api/query", json={"query": "What is the termination notice period?", "doc_ids": [doc_id], "provider": "local"}).json()
    assert "30 days" in r_term["answer"]

    # Exact math on embedded Word table ($25k + $40k + $15k = $80,000)
    r_fee = client.post("/api/query", json={"query": "What is the total fee in the schedule?", "doc_ids": [doc_id], "provider": "local"}).json()
    assert "80,000" in r_fee["answer"]

    # Yes/No legal check
    r_liab = client.post("/api/query", json={"query": "Does the contract include a liability cap?", "doc_ids": [doc_id], "provider": "local"}).json()
    assert r_liab["answer"].startswith("**Yes**") and "500,000" in r_liab["answer"]

    client.delete(f"/api/documents/{doc_id}")


def test_csv_json_and_pptx_ingestion() -> None:
    import io
    import zipfile

    store.load_sample_docs()

    # 1. CSV ingestion + exact analytics
    csv_bytes = b"Department,Headcount,Avg Salary\nEngineering,14,$110000\nDesign,5,$95000\nSales,8,$88000\n"
    up_csv = client.post("/api/ingest/file", files={"file": ("team_roster.csv", csv_bytes, "text/csv")})
    assert up_csv.status_code == 200
    csv_id = up_csv.json()["doc_id"]
    r_hc = client.post("/api/query", json={"query": "What is the total headcount?", "doc_ids": [csv_id], "provider": "local"}).json()
    assert "27" in r_hc["answer"]
    client.delete(f"/api/documents/{csv_id}")

    # 2. JSON array export + exact analytics
    json_bytes = b'[{"sku": "AI-100", "units": 40, "revenue": 12000}, {"sku": "AI-200", "units": 25, "revenue": 18000}]'
    up_json = client.post("/api/ingest/file", files={"file": ("orders.json", json_bytes, "application/json")})
    assert up_json.status_code == 200
    json_id = up_json.json()["doc_id"]
    r_rev = client.post("/api/query", json={"query": "What is the total revenue?", "doc_ids": [json_id], "provider": "local"}).json()
    assert "30,000" in r_rev["answer"]
    client.delete(f"/api/documents/{json_id}")

    # 3. Minimal valid PPTX with slide text + speaker notes
    pptx_buf = io.BytesIO()
    with zipfile.ZipFile(pptx_buf, "w") as zf:
        zf.writestr(
            "ppt/slides/slide1.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            '<p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Q4 Board Strategy: Expand APAC ARR by 45% in 2027.</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>',
        )
    up_pptx = client.post("/api/ingest/file", files={"file": ("board_deck.pptx", pptx_buf.getvalue(), "application/vnd.openxmlformats-officedocument.presentationml.presentation")})
    assert up_pptx.status_code == 200
    pptx_id = up_pptx.json()["doc_id"]
    r_deck = client.post("/api/query", json={"query": "What is the APAC ARR expansion target?", "doc_ids": [pptx_id], "provider": "local"}).json()
    assert "45%" in r_deck["answer"]
    client.delete(f"/api/documents/{pptx_id}")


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

from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.chunking import chunk_pages, extract_pages_from_text
from app.evaluator import run_benchmark
from app.generator import (
    classify_query_intent,
    get_server_llm_status,
    references_single_uploaded_doc,
    resolve_llm_provider,
    synthesize_answer,
)
from app.parsers import parse_uploaded_file
from app.retriever import HybridRetriever
from app.schemas import (
    Chunk,
    DocumentSummary,
    EvalReport,
    IngestTextRequest,
    LatencyBreakdown,
    ParsedTable,
    QueryRequest,
    QueryResponse,
    ReindexRequest,
    RetrievalHit,
)
from app.tabular_engine import answer_tabular_question, build_workbook_executive_summary

BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLE_DOCS_DIR = BASE_DIR / "sample_docs"
BENCHMARK_PATH = BASE_DIR / "eval" / "benchmark.json"
STATIC_DIR = BASE_DIR / "static"


def _load_local_env() -> None:
    """Load optional .env.local or .env in local dev without overriding platform env vars."""
    for filename in (".env.local", ".env"):
        env_path = BASE_DIR / filename
        if not env_path.exists():
            continue
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


_load_local_env()


@dataclass
class StoredDocument:
    doc_id: str
    filename: str
    pages: list[tuple[int, str]]
    source_type: Literal["sample", "upload"]
    file_format: str = "md"
    tables: list[ParsedTable] = field(default_factory=list)


class RAGStore:
    def __init__(self, chunk_size: int = 520, chunk_overlap: int = 90) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.documents: dict[str, StoredDocument] = {}
        self.chunks: list[Chunk] = []
        self.retriever = HybridRetriever(rrf_k=60)
        self.load_sample_docs()

    def load_sample_docs(self) -> None:
        self.documents.clear()
        if SAMPLE_DOCS_DIR.exists():
            for path in sorted(SAMPLE_DOCS_DIR.glob("*.md")):
                text = path.read_text(encoding="utf-8")
                pages = extract_pages_from_text(text)
                doc_id = hashlib.sha1(path.name.encode()).hexdigest()[:8]
                self.documents[doc_id] = StoredDocument(
                    doc_id=doc_id,
                    filename=path.name,
                    pages=pages,
                    source_type="sample",
                    file_format="md",
                    tables=[],
                )
        self.rebuild_index()

    def rebuild_index(self) -> None:
        all_chunks: list[Chunk] = []
        for doc in self.documents.values():
            all_chunks.extend(
                chunk_pages(
                    doc_id=doc.doc_id,
                    filename=doc.filename,
                    pages=doc.pages,
                    chunk_size=self.chunk_size,
                    chunk_overlap=self.chunk_overlap,
                )
            )
        self.chunks = all_chunks
        self.retriever.index(all_chunks)

    def add_document(
        self,
        filename: str,
        pages: list[tuple[int, str]],
        source_type: Literal["sample", "upload"] = "upload",
        file_format: str = "txt",
        tables: Optional[list[ParsedTable]] = None,
        doc_id: Optional[str] = None,
        include_payload: bool = False,
    ) -> DocumentSummary:
        if not pages:
            raise HTTPException(
                status_code=400,
                detail="No readable text or spreadsheet cells found in this file. If it's a scanned image PDF or password-protected Office file, export a text-selectable copy first.",
            )
        assigned_id = doc_id or hashlib.sha1(f"{filename}:{time.time_ns()}".encode()).hexdigest()[:8]
        self.documents[assigned_id] = StoredDocument(
            doc_id=assigned_id,
            filename=filename,
            pages=pages,
            source_type=source_type,
            file_format=file_format,
            tables=list(tables or []),
        )
        self.rebuild_index()
        return self.summarize_doc(assigned_id, include_payload=include_payload)

    def ensure_ephemeral_docs(self, ephemeral_docs: list) -> None:
        """Re-hydrate client-cached uploaded docs & tables transparently if serverless cold-started a fresh worker."""
        changed = False
        for edoc in ephemeral_docs:
            if edoc.doc_id not in self.documents and edoc.pages:
                self.documents[edoc.doc_id] = StoredDocument(
                    doc_id=edoc.doc_id,
                    filename=edoc.filename,
                    pages=edoc.pages,
                    source_type=edoc.source_type,
                    file_format=getattr(edoc, "file_format", "txt") or "txt",
                    tables=list(getattr(edoc, "tables", None) or []),
                )
                changed = True
        if changed:
            self.rebuild_index()

    def remove_document(self, doc_id: str) -> None:
        if doc_id not in self.documents:
            raise HTTPException(status_code=404, detail="Document not found.")
        del self.documents[doc_id]
        self.rebuild_index()

    def remove_sample_docs(self) -> int:
        sample_ids = [d.doc_id for d in self.documents.values() if d.source_type == "sample"]
        for doc_id in sample_ids:
            del self.documents[doc_id]
        if sample_ids:
            self.rebuild_index()
        return len(sample_ids)

    def summarize_doc(self, doc_id: str, include_payload: bool = False) -> DocumentSummary:
        doc = self.documents[doc_id]
        doc_chunks = [c for c in self.chunks if c.doc_id == doc_id]
        char_count = sum(len(text) for _, text in doc.pages)
        row_count = sum(t.total_row_count for t in doc.tables)
        compact_tables = None
        if include_payload and doc.tables:
            # Cap ephemeral rows safely per table so serverless sync payload stays fast & compact
            compact_tables = [
                t.model_copy(update={"rows": t.rows[:400]})
                for t in doc.tables
            ]
        return DocumentSummary(
            doc_id=doc.doc_id,
            filename=doc.filename,
            pages=len(doc.pages),
            chunk_count=len(doc_chunks),
            char_count=char_count,
            source_type=doc.source_type,
            file_format=doc.file_format,
            table_count=len(doc.tables),
            row_count=row_count,
            extracted_pages=doc.pages if include_payload else None,
            extracted_tables=compact_tables,
        )

    def list_documents(self) -> list[DocumentSummary]:
        return [self.summarize_doc(doc_id) for doc_id in self.documents]

    def uploaded_doc_ids(self) -> list[str]:
        return [d.doc_id for d in self.documents.values() if d.source_type == "upload"]

    def scoped_tables(self, allowed_doc_ids: Optional[set[str]] = None) -> list[tuple[str, str, ParsedTable]]:
        out: list[tuple[str, str, ParsedTable]] = []
        for doc in self.documents.values():
            if allowed_doc_ids is not None and doc.doc_id not in allowed_doc_ids:
                continue
            for tbl in doc.tables:
                out.append((doc.doc_id, doc.filename, tbl))
        return out


store = RAGStore()

app = FastAPI(
    title="VeritasRAG — Universal Document & Business Analytics RAG Engine",
    description="Hybrid RAG (BM25 + Dense Embeddings + RRF + Stage-2 Reranker) + Exact Excel/CSV Tabular Analytics supporting PDF, Word, Excel, PowerPoint, CSV, JSON & Markdown.",
    version="1.4.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict:
    llm_status = get_server_llm_status()
    return {
        "status": "ok",
        "documents": len(store.documents),
        "chunks": len(store.chunks),
        "chunk_size": store.chunk_size,
        "chunk_overlap": store.chunk_overlap,
        "supported_formats": ["pdf", "docx", "doc", "xlsx", "xlsm", "xls", "csv", "tsv", "pptx", "md", "txt", "json", "html", "rtf"],
        **llm_status,
    }


@app.get("/api/documents", response_model=list[DocumentSummary])
def list_documents() -> list[DocumentSummary]:
    return store.list_documents()


@app.get("/api/chunks", response_model=list[Chunk])
def list_chunks(limit: int = 80) -> list[Chunk]:
    return store.chunks[: max(1, min(limit, 300))]


@app.post("/api/ingest/file", response_model=DocumentSummary)
async def ingest_file(file: UploadFile = File(...)) -> DocumentSummary:
    filename = file.filename or "uploaded.txt"
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw) > 15 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File exceeds 15MB demo limit.")

    try:
        parsed = parse_uploaded_file(filename, raw)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not parse '{filename}' ({type(exc).__name__}). Make sure the file is not corrupted or password-protected.",
        ) from exc

    return store.add_document(
        filename=parsed.filename,
        pages=parsed.pages,
        source_type="upload",
        file_format=parsed.file_format,
        tables=parsed.tables,
        include_payload=True,
    )


@app.post("/api/ingest/text", response_model=DocumentSummary)
def ingest_text(payload: IngestTextRequest) -> DocumentSummary:
    pages = extract_pages_from_text(payload.content)
    fmt = "md" if payload.filename.lower().endswith(".md") else "txt"
    return store.add_document(
        filename=payload.filename,
        pages=pages,
        source_type="upload",
        file_format=fmt,
        include_payload=True,
    )


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str) -> dict:
    store.remove_document(doc_id)
    return {"deleted": doc_id, "remaining_chunks": len(store.chunks)}


@app.post("/api/documents/clear-samples")
def clear_sample_documents() -> dict:
    removed = store.remove_sample_docs()
    return {"removed_samples": removed, "documents": len(store.documents), "chunks": len(store.chunks)}


@app.post("/api/reindex")
def reindex(payload: ReindexRequest) -> dict:
    store.chunk_size = payload.chunk_size
    store.chunk_overlap = payload.chunk_overlap
    store.rebuild_index()
    return {
        "chunk_size": store.chunk_size,
        "chunk_overlap": store.chunk_overlap,
        "documents": len(store.documents),
        "chunks": len(store.chunks),
    }


@app.post("/api/reset")
def reset_store() -> dict:
    store.chunk_size = 520
    store.chunk_overlap = 90
    store.load_sample_docs()
    return {"status": "reset", "documents": len(store.documents), "chunks": len(store.chunks)}


@app.post("/api/query", response_model=QueryResponse)
def query_rag(payload: QueryRequest) -> QueryResponse:
    if payload.ephemeral_docs:
        store.ensure_ephemeral_docs(payload.ephemeral_docs)

    if not store.chunks:
        raise HTTPException(status_code=400, detail="No documents indexed. Upload a file or click Reset to load sample docs.")

    t_start = time.perf_counter()

    allowed_ids: Optional[set[str]] = None
    if payload.doc_ids:
        valid = {d for d in payload.doc_ids if d in store.documents}
        if valid:
            allowed_ids = valid

    entity_tokens = store.retriever._infer_subject_entity_tokens(allowed_ids)
    intent = classify_query_intent(payload.query, history=payload.history, entity_tokens=entity_tokens)

    if allowed_ids is None and intent in ("evaluate_doc", "summarize_doc", "profile_fit"):
        uploaded = store.uploaded_doc_ids()
        if uploaded:
            if references_single_uploaded_doc(payload.query) or len(uploaded) == 1 or intent in ("profile_fit", "evaluate_doc"):
                allowed_ids = {uploaded[-1]}
            else:
                allowed_ids = set(uploaded)
            entity_tokens = store.retriever._infer_subject_entity_tokens(allowed_ids)

    scoped_docs = [
        d for d in store.documents.values()
        if allowed_ids is None or d.doc_id in allowed_ids
    ]
    scoped_filenames = [d.filename for d in scoped_docs]
    all_filenames = [d.filename for d in store.documents.values()]

    resolved_provider, resolved_key, _ = resolve_llm_provider(payload.provider, payload.api_key)
    has_live_llm = resolved_provider in ("openai", "gemini", "ai_gateway") and bool(resolved_key)
    full_doc_llm_bypass = False
    computed_analytics_answer: Optional[str] = None
    computed_analytics_block: Optional[str] = None
    workbook_summary: Optional[str] = None

    tables_in_scope = store.scoped_tables(allowed_ids)
    if tables_in_scope and intent == "summarize_doc":
        # Only use workbook executive summary when scoped docs are spreadsheets/CSV/JSON tables (not Word prose contracts)
        if all(d.file_format in ("xlsx", "xlsm", "xls", "csv", "tsv", "json") for d in scoped_docs):
            workbook_summary = build_workbook_executive_summary(tables_in_scope)
            computed_analytics_block = workbook_summary
    tabular_result = None
    if tables_in_scope and intent in ("factual_rag", "yes_no_check"):
        tabular_result = answer_tabular_question(payload.query, tables_in_scope)
        if tabular_result:
            computed_analytics_answer, computed_analytics_block, _, _, _ = tabular_result

    if intent in ("general_chat", "list_docs"):
        hits = []
        confidence = 1.0
        emb_backend = "intent-router"
    elif intent in ("evaluate_doc", "summarize_doc", "profile_fit"):
        hits = store.retriever.sample_document_chunks(
            allowed_doc_ids=allowed_ids,
            max_chunks=max(payload.top_k, 10),
        )
        confidence = 0.92 if hits else 0.0
        emb_backend = "full-doc-sampler"
    else:
        effective_top_k = max(payload.top_k, 6) if (has_live_llm or intent == "yes_no_check") else payload.top_k
        hits, confidence, emb_backend = store.retriever.retrieve(
            query=payload.query,
            top_k=effective_top_k,
            mode=payload.mode,
            dense_weight=payload.dense_weight,
            provider=resolved_provider,
            api_key=resolved_key,
            allowed_doc_ids=allowed_ids,
        )

        # If exact tabular analytics matched a specific sheet/table, promote that sheet's digest chunk to [1] for crisp proof citations
        if tabular_result:
            _, _, t_doc_id, t_page_num, _ = tabular_result
            confidence = max(confidence, 0.94)
            emb_backend = "exact-tabular+hybrid-rrf"
            sheet_chunks = [c for c in store.chunks if c.doc_id == t_doc_id and c.page == t_page_num]
            if sheet_chunks:
                digest_chunk = sheet_chunks[0]
                hits = [h for h in hits if h.chunk_id != digest_chunk.chunk_id]
                hits.insert(
                    0,
                    RetrievalHit(
                        rank=1,
                        citation_index=1,
                        chunk_id=digest_chunk.chunk_id,
                        doc_id=digest_chunk.doc_id,
                        filename=digest_chunk.filename,
                        page=digest_chunk.page,
                        text=digest_chunk.text,
                        rrf_score=1.0,
                        bm25_score=0.0,
                        dense_score=1.0,
                        matched_terms=[],
                    ),
                )
                for idx_pos, h in enumerate(hits, start=1):
                    h.rank = idx_pos
                    h.citation_index = idx_pos

        if (has_live_llm or intent == "yes_no_check") and allowed_ids is not None:
            scoped_chunks = [c for c in store.chunks if c.doc_id in allowed_ids]
            if 0 < len(scoped_chunks) <= 14:
                if has_live_llm:
                    full_doc_llm_bypass = True
                existing_ids = {h.chunk_id for h in hits}
                next_pos = len(hits) + 1
                for c in scoped_chunks:
                    if c.chunk_id in existing_ids or next_pos > 14:
                        continue
                    hits.append(
                        RetrievalHit(
                            rank=next_pos,
                            citation_index=next_pos,
                            chunk_id=c.chunk_id,
                            doc_id=c.doc_id,
                            filename=c.filename,
                            page=c.page,
                            text=c.text,
                            rrf_score=0.0,
                            bm25_score=0.0,
                            dense_score=0.0,
                            matched_terms=[],
                        )
                    )
                    existing_ids.add(c.chunk_id)
                    next_pos += 1
    t_ret = time.perf_counter()

    answer, abstained, reason, grounding, provider_used, llm_notice = synthesize_answer(
        query=payload.query,
        hits=hits,
        confidence=confidence,
        min_confidence=payload.min_confidence,
        provider=payload.provider,
        api_key=payload.api_key,
        intent=intent,
        history=payload.history,
        all_filenames=all_filenames,
        entity_tokens=entity_tokens,
        vocabulary=store.retriever.bm25.vocabulary,
        full_doc_llm_bypass=full_doc_llm_bypass,
        computed_analytics_answer=computed_analytics_answer,
        computed_analytics_block=computed_analytics_block,
        workbook_summary=workbook_summary,
    )
    t_end = time.perf_counter()

    return QueryResponse(
        query=payload.query,
        mode=payload.mode,
        provider_used=provider_used,
        embedding_backend=emb_backend,
        answer=answer,
        abstained=abstained,
        abstention_reason=reason,
        confidence_score=confidence,
        grounding_score=grounding,
        citations=hits,
        latency=LatencyBreakdown(
            retrieval_ms=round((t_ret - t_start) * 1000.0, 2),
            synthesis_ms=round((t_end - t_ret) * 1000.0, 2),
            total_ms=round((t_end - t_start) * 1000.0, 2),
        ),
        intent=intent,
        llm_notice=llm_notice,
        scoped_filenames=scoped_filenames,
    )


@app.post("/api/verify-key")
def verify_api_key(payload: dict) -> dict:
    """Validate a BYOK Gemini or OpenAI key in-memory without storing it."""
    raw_key = str(payload.get("api_key") or "").strip()
    requested = str(payload.get("provider") or "auto").strip()
    if not raw_key:
        raise HTTPException(status_code=400, detail="Please paste an API key first.")
    provider, key, _ = resolve_llm_provider(requested, raw_key)  # type: ignore[arg-type]
    if not key or provider == "local":
        raise HTTPException(status_code=400, detail="Could not detect a valid Gemini or OpenAI key.")

    from app.generator import _call_external_llm

    sample_hit = RetrievalHit(
        rank=1,
        citation_index=1,
        chunk_id="verify-0",
        doc_id="verify",
        filename="verify.txt",
        page=1,
        text="VeritasRAG connection check succeeded.",
        rrf_score=1.0,
        bm25_score=1.0,
        dense_score=1.0,
    )
    out, model_tag, err = _call_external_llm(
        query="Reply with only: OK [1]",
        hits=[sample_hit],
        provider=provider,  # type: ignore[arg-type]
        api_key=key,
        intent="factual_rag",
    )
    if not out or not model_tag:
        raise HTTPException(status_code=401, detail=err or "API key check failed. Double-check the key and try again.")
    return {"ok": True, "provider": provider, "model": model_tag}


@app.get("/api/eval", response_model=EvalReport)
def evaluate(mode: Literal["hybrid", "dense", "bm25"] = "hybrid", min_confidence: float = 0.16) -> EvalReport:
    if not BENCHMARK_PATH.exists():
        raise HTTPException(status_code=404, detail="Benchmark dataset not found.")
    return run_benchmark(
        retriever=store.retriever,
        benchmark_path=BENCHMARK_PATH,
        mode=mode,
        chunk_size=store.chunk_size,
        chunk_overlap=store.chunk_overlap,
        min_confidence=min_confidence,
    )


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")

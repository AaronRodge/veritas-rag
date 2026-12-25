from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.chunking import chunk_pages, extract_pages_from_pdf, extract_pages_from_text
from app.evaluator import run_benchmark
from app.generator import (
    classify_query_intent,
    get_server_llm_status,
    references_single_uploaded_doc,
    resolve_llm_provider,
    synthesize_answer,
)
from app.retriever import HybridRetriever
from app.schemas import (
    Chunk,
    DocumentSummary,
    EvalReport,
    IngestTextRequest,
    LatencyBreakdown,
    QueryRequest,
    QueryResponse,
    ReindexRequest,
    RetrievalHit,
)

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
        doc_id: Optional[str] = None,
        include_pages: bool = False,
    ) -> DocumentSummary:
        if not pages:
            raise HTTPException(status_code=400, detail="No readable text found in document.")
        assigned_id = doc_id or hashlib.sha1(f"{filename}:{time.time_ns()}".encode()).hexdigest()[:8]
        self.documents[assigned_id] = StoredDocument(
            doc_id=assigned_id,
            filename=filename,
            pages=pages,
            source_type=source_type,
        )
        self.rebuild_index()
        return self.summarize_doc(assigned_id, include_pages=include_pages)

    def ensure_ephemeral_docs(self, ephemeral_docs: list) -> None:
        """Re-hydrate client-cached uploaded docs transparently if serverless cold-started a fresh worker."""
        changed = False
        for edoc in ephemeral_docs:
            if edoc.doc_id not in self.documents and edoc.pages:
                self.documents[edoc.doc_id] = StoredDocument(
                    doc_id=edoc.doc_id,
                    filename=edoc.filename,
                    pages=edoc.pages,
                    source_type=edoc.source_type,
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

    def summarize_doc(self, doc_id: str, include_pages: bool = False) -> DocumentSummary:
        doc = self.documents[doc_id]
        doc_chunks = [c for c in self.chunks if c.doc_id == doc_id]
        char_count = sum(len(text) for _, text in doc.pages)
        return DocumentSummary(
            doc_id=doc.doc_id,
            filename=doc.filename,
            pages=len(doc.pages),
            chunk_count=len(doc_chunks),
            char_count=char_count,
            source_type=doc.source_type,
            extracted_pages=doc.pages if include_pages else None,
        )

    def list_documents(self) -> list[DocumentSummary]:
        return [self.summarize_doc(doc_id) for doc_id in self.documents]

    def uploaded_doc_ids(self) -> list[str]:
        return [d.doc_id for d in self.documents.values() if d.source_type == "upload"]


store = RAGStore()

app = FastAPI(
    title="VeritasRAG — Hybrid RAG Engine",
    description="Production-style Hybrid RAG (BM25 + Dense Embeddings + RRF) with inline citations, abstention guardrails & automated eval.",
    version="1.2.0",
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
    if len(raw) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File exceeds 10MB demo limit.")

    if filename.lower().endswith(".pdf"):
        pages = extract_pages_from_pdf(raw)
    else:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("latin-1", errors="ignore")
        pages = extract_pages_from_text(text)

    return store.add_document(filename=filename, pages=pages, source_type="upload", include_pages=True)


@app.post("/api/ingest/text", response_model=DocumentSummary)
def ingest_text(payload: IngestTextRequest) -> DocumentSummary:
    pages = extract_pages_from_text(payload.content)
    return store.add_document(filename=payload.filename, pages=pages, source_type="upload", include_pages=True)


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
    intent = classify_query_intent(payload.query, history=payload.history)

    # Determine target document scope cleanly
    allowed_ids: Optional[set[str]] = None
    if payload.doc_ids:
        valid = {d for d in payload.doc_ids if d in store.documents}
        if valid:
            allowed_ids = valid

    # When the user asks holistically about "the document" / "this pdf" / profile fit and has uploaded a file,
    # focus cleanly on their most recent uploaded document unless they explicitly scoped otherwise.
    if allowed_ids is None and intent in ("evaluate_doc", "summarize_doc", "profile_fit"):
        uploaded = store.uploaded_doc_ids()
        if uploaded:
            if references_single_uploaded_doc(payload.query) or len(uploaded) == 1 or intent == "profile_fit":
                allowed_ids = {uploaded[-1]}
            else:
                allowed_ids = set(uploaded)

    scoped_docs = [
        d for d in store.documents.values()
        if allowed_ids is None or d.doc_id in allowed_ids
    ]
    scoped_filenames = [d.filename for d in scoped_docs]
    all_filenames = [d.filename for d in store.documents.values()]

    resolved_provider, resolved_key, _ = resolve_llm_provider(payload.provider, payload.api_key)
    has_live_llm = resolved_provider in ("openai", "gemini", "ai_gateway") and bool(resolved_key)
    entity_tokens = store.retriever._infer_subject_entity_tokens(allowed_ids)
    full_doc_llm_bypass = False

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
        # For yes/no checks on a compact focused document (<= 14 chunks), inspect ALL chunks so we never falsely say "No" to a skill on page 2!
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

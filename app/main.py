from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.chunking import chunk_pages, extract_pages_from_pdf, extract_pages_from_text
from app.evaluator import run_benchmark
from app.generator import synthesize_answer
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
)

BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLE_DOCS_DIR = BASE_DIR / "sample_docs"
BENCHMARK_PATH = BASE_DIR / "eval" / "benchmark.json"
STATIC_DIR = BASE_DIR / "static"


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

    def add_document(self, filename: str, pages: list[tuple[int, str]], source_type: Literal["sample", "upload"] = "upload") -> DocumentSummary:
        if not pages:
            raise HTTPException(status_code=400, detail="No readable text found in document.")
        doc_id = hashlib.sha1(f"{filename}:{time.time_ns()}".encode()).hexdigest()[:8]
        self.documents[doc_id] = StoredDocument(
            doc_id=doc_id,
            filename=filename,
            pages=pages,
            source_type=source_type,
        )
        self.rebuild_index()
        return self.summarize_doc(doc_id)

    def remove_document(self, doc_id: str) -> None:
        if doc_id not in self.documents:
            raise HTTPException(status_code=404, detail="Document not found.")
        del self.documents[doc_id]
        self.rebuild_index()

    def summarize_doc(self, doc_id: str) -> DocumentSummary:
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
        )

    def list_documents(self) -> list[DocumentSummary]:
        return [self.summarize_doc(doc_id) for doc_id in self.documents]


store = RAGStore()

app = FastAPI(
    title="VeritasRAG — Hybrid RAG Engine",
    description="Production-style Hybrid RAG (BM25 + Dense Embeddings + RRF) with inline citations, abstention guardrails & automated eval.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "documents": len(store.documents),
        "chunks": len(store.chunks),
        "chunk_size": store.chunk_size,
        "chunk_overlap": store.chunk_overlap,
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

    return store.add_document(filename=filename, pages=pages, source_type="upload")


@app.post("/api/ingest/text", response_model=DocumentSummary)
def ingest_text(payload: IngestTextRequest) -> DocumentSummary:
    pages = extract_pages_from_text(payload.content)
    return store.add_document(filename=payload.filename, pages=pages, source_type="upload")


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str) -> dict:
    store.remove_document(doc_id)
    return {"deleted": doc_id, "remaining_chunks": len(store.chunks)}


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
    if not store.chunks:
        raise HTTPException(status_code=400, detail="No documents indexed. Upload a file or reset sample docs.")

    t_start = time.perf_counter()
    hits, confidence, emb_backend = store.retriever.retrieve(
        query=payload.query,
        top_k=payload.top_k,
        mode=payload.mode,
        dense_weight=payload.dense_weight,
        provider=payload.provider,
        api_key=payload.api_key,
    )
    t_ret = time.perf_counter()

    answer, abstained, reason, grounding, provider_used = synthesize_answer(
        query=payload.query,
        hits=hits,
        confidence=confidence,
        min_confidence=payload.min_confidence,
        provider=payload.provider,
        api_key=payload.api_key,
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
    )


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

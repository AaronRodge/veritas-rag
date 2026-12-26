from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    filename: str
    page: int = 1
    chunk_index: int
    char_start: int
    char_end: int
    text: str
    token_estimate: int


class ParsedTable(BaseModel):
    sheet_name: str
    page_num: int = 1
    headers: list[str]
    rows: list[dict[str, str]]
    summary_rows: list[dict[str, str]] = Field(default_factory=list)
    numeric_columns: list[str] = Field(default_factory=list)
    percent_columns: list[str] = Field(default_factory=list)
    currency_symbols: dict[str, str] = Field(default_factory=dict)
    categorical_columns: list[str] = Field(default_factory=list)
    label_column: Optional[str] = None
    notes: list[str] = Field(default_factory=list)
    total_row_count: int = 0


class DocumentSummary(BaseModel):
    doc_id: str
    filename: str
    pages: int
    chunk_count: int
    char_count: int
    source_type: Literal["sample", "upload"] = "upload"
    file_format: str = "md"
    table_count: int = 0
    row_count: int = 0
    extracted_pages: Optional[list[tuple[int, str]]] = None
    extracted_tables: Optional[list[ParsedTable]] = None


class RetrievalHit(BaseModel):
    rank: int
    citation_index: int
    chunk_id: str
    doc_id: str
    filename: str
    page: int
    text: str
    rrf_score: float
    bm25_score: float
    dense_score: float
    bm25_rank: Optional[int] = None
    dense_rank: Optional[int] = None
    matched_terms: list[str] = Field(default_factory=list)


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=2500)


class EphemeralDoc(BaseModel):
    doc_id: str
    filename: str
    pages: list[tuple[int, str]]
    source_type: Literal["sample", "upload"] = "upload"
    file_format: str = "txt"
    tables: list[ParsedTable] = Field(default_factory=list)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1200)
    top_k: int = Field(default=4, ge=1, le=10)
    mode: Literal["hybrid", "dense", "bm25"] = "hybrid"
    dense_weight: float = Field(default=0.55, ge=0.0, le=1.0)
    min_confidence: float = Field(default=0.16, ge=0.0, le=1.0)
    provider: Literal["auto", "local", "openai", "gemini", "ai_gateway"] = "auto"
    api_key: Optional[str] = Field(default=None, description="Optional BYOK API key (in-memory only, never persisted).")
    doc_ids: Optional[list[str]] = Field(default=None, description="Optional subset of document IDs to query.")
    history: list[ChatTurn] = Field(default_factory=list, description="Recent conversation turns for follow-up context.")
    ephemeral_docs: list[EphemeralDoc] = Field(
        default_factory=list,
        description="Optional client-cached uploaded docs to survive serverless cold starts seamlessly.",
    )


class LatencyBreakdown(BaseModel):
    retrieval_ms: float
    synthesis_ms: float
    total_ms: float


class QueryResponse(BaseModel):
    query: str
    mode: str
    provider_used: str
    embedding_backend: str
    answer: str
    abstained: bool
    abstention_reason: Optional[str] = None
    confidence_score: float
    grounding_score: float
    citations: list[RetrievalHit]
    latency: LatencyBreakdown
    intent: str = "factual_rag"
    llm_notice: Optional[str] = None
    scoped_filenames: list[str] = Field(default_factory=list)


class ReindexRequest(BaseModel):
    chunk_size: int = Field(default=520, ge=180, le=1800)
    chunk_overlap: int = Field(default=90, ge=0, le=400)


class IngestTextRequest(BaseModel):
    filename: str = Field(..., min_length=1, max_length=120)
    content: str = Field(..., min_length=20)


class EvalCaseResult(BaseModel):
    case_id: str
    question: str
    expected_doc: Optional[str]
    should_abstain: bool
    abstained: bool
    top_doc: Optional[str]
    hit_at_1: bool
    hit_at_3: bool
    reciprocal_rank: float
    abstention_correct: bool
    grounding_score: float
    latency_ms: float


class EvalReport(BaseModel):
    mode: str
    chunk_size: int
    chunk_overlap: int
    total_cases: int
    answerable_cases: int
    unanswerable_cases: int
    recall_at_1: float
    recall_at_3: float
    mrr: float
    abstention_accuracy: float
    avg_grounding_score: float
    avg_latency_ms: float
    results: list[EvalCaseResult]

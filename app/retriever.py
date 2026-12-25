from __future__ import annotations

import math
import re
from collections import Counter
from typing import Literal, Optional

import httpx
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from app.schemas import Chunk, RetrievalHit

STOPWORDS = {
    "a", "about", "all", "am", "an", "and", "any", "are", "as", "at", "be",
    "been", "being", "but", "by", "can", "could", "did", "do", "does", "done",
    "for", "from", "get", "give", "got", "had", "has", "have", "here", "how",
    "i", "if", "in", "into", "is", "it", "its", "just", "know", "let", "like",
    "make", "me", "more", "most", "much", "my", "no", "not", "now", "of", "on",
    "only", "or", "other", "our", "out", "please", "really", "say", "see",
    "should", "show", "so", "some", "tell", "than", "that", "the", "their",
    "them", "then", "there", "these", "they", "thing", "this", "those", "to",
    "too", "us", "very", "want", "was", "we", "well", "were", "what", "when",
    "where", "which", "who", "why", "will", "with", "would", "you", "your",
}

# Meta-query words that refer to the query format / container rather than document facts
QUERY_META_STOPWORDS = {
    "doc", "docs", "document", "documents", "file", "files", "pdf", "pdfs",
    "page", "pages", "text", "content", "contents", "number", "numnber",
    "explain", "explanation", "describe", "answer", "question", "detail",
    "details", "info", "information", "simply", "short", "brief", "briefly",
}


def tokenize(text: str, strip_meta: bool = False) -> list[str]:
    raw = re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_\-\.]*[a-zA-Z0-9]|[a-zA-Z0-9]", text.lower())
    blocked = STOPWORDS | QUERY_META_STOPWORDS if strip_meta else STOPWORDS
    return [tok for tok in raw if len(tok) > 1 and tok not in blocked]


class BM25Index:
    """Pure Python/NumPy Okapi BM25 retriever (k1=1.5, b=0.75)."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_freqs: Counter[str] = Counter()
        self.term_freqs: list[Counter[str]] = []
        self.doc_lens: np.ndarray = np.array([], dtype=np.float64)
        self.avgdl: float = 0.0
        self.num_docs: int = 0

    def fit(self, texts: list[str]) -> None:
        self.doc_freqs = Counter()
        self.term_freqs = []
        lengths: list[int] = []

        for text in texts:
            tokens = tokenize(text)
            tf = Counter(tokens)
            self.term_freqs.append(tf)
            lengths.append(len(tokens))
            for term in tf.keys():
                self.doc_freqs[term] += 1

        self.num_docs = len(texts)
        self.doc_lens = np.array(lengths, dtype=np.float64) if lengths else np.array([], dtype=np.float64)
        self.avgdl = float(np.mean(self.doc_lens)) if self.num_docs > 0 and np.sum(self.doc_lens) > 0 else 1.0

    def score(self, query: str) -> tuple[np.ndarray, list[str]]:
        if self.num_docs == 0:
            return np.array([], dtype=np.float64), []

        q_tokens = tokenize(query, strip_meta=True) or tokenize(query, strip_meta=False)
        scores = np.zeros(self.num_docs, dtype=np.float64)
        if not q_tokens:
            return scores, []

        for term in q_tokens:
            df = self.doc_freqs.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (self.num_docs - df + 0.5) / (df + 0.5))
            for i, tf_map in enumerate(self.term_freqs):
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                dl = self.doc_lens[i]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                scores[i] += idf * ((tf * (self.k1 + 1.0)) / denom)

        return scores, sorted(set(q_tokens))


class LocalDenseIndex:
    """Zero-dependency dense semantic index using sublinear TF-IDF + TruncatedSVD (LSA)."""

    def __init__(self, max_components: int = 96) -> None:
        self.max_components = max_components
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.svd: Optional[TruncatedSVD] = None
        self.doc_matrix: Optional[np.ndarray] = None
        self.use_svd: bool = False

    def fit(self, texts: list[str]) -> None:
        if not texts:
            self.doc_matrix = None
            return

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words="english",
            max_features=8000,
        )
        tfidf = self.vectorizer.fit_transform(texts)
        n_samples, n_features = tfidf.shape

        target_dim = min(self.max_components, n_samples - 1, n_features - 1)
        if target_dim >= 12:
            self.svd = TruncatedSVD(n_components=target_dim, random_state=42)
            reduced = self.svd.fit_transform(tfidf)
            self.doc_matrix = normalize(reduced, norm="l2")
            self.use_svd = True
        else:
            self.svd = None
            self.doc_matrix = normalize(tfidf.toarray(), norm="l2")
            self.use_svd = False

    def score(self, query: str) -> np.ndarray:
        if self.vectorizer is None or self.doc_matrix is None:
            return np.array([], dtype=np.float64)

        cleaned_tokens = tokenize(query, strip_meta=True)
        effective_query = " ".join(cleaned_tokens) if cleaned_tokens else query
        q_tfidf = self.vectorizer.transform([effective_query])
        if self.use_svd and self.svd is not None:
            q_vec = self.svd.transform(q_tfidf)
        else:
            q_vec = q_tfidf.toarray()

        norm = float(np.linalg.norm(q_vec))
        if norm == 0.0:
            return np.zeros(self.doc_matrix.shape[0], dtype=np.float64)
        q_vec = q_vec / norm
        sims = (self.doc_matrix @ q_vec.T).ravel()
        return np.clip(sims, 0.0, 1.0)


def _fetch_external_embeddings(
    texts: list[str],
    provider: Literal["openai", "gemini"],
    api_key: str,
) -> tuple[Optional[np.ndarray], Optional[str]]:
    """Optional live neural embeddings via OpenAI or Gemini batch APIs."""
    try:
        with httpx.Client(timeout=18.0) as client:
            if provider == "openai":
                resp = client.post(
                    "https://api.openai.com/v1/embeddings",
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={"model": "text-embedding-3-small", "input": texts},
                )
                resp.raise_for_status()
                items = sorted(resp.json()["data"], key=lambda x: x["index"])
                arr = np.array([item["embedding"] for item in items], dtype=np.float64)
                return normalize(arr, norm="l2"), "openai/text-embedding-3-small"

            if provider == "gemini":
                for model_name in ("gemini-embedding-001", "text-embedding-004"):
                    try:
                        requests_payload = [
                            {
                                "model": f"models/{model_name}",
                                "content": {"parts": [{"text": t}]},
                            }
                            for t in texts
                        ]
                        resp = client.post(
                            f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:batchEmbedContents?key={api_key}",
                            json={"requests": requests_payload},
                        )
                        if resp.status_code == 404:
                            continue
                        resp.raise_for_status()
                        embeddings = resp.json().get("embeddings", [])
                        if len(embeddings) == len(texts):
                            arr = np.array([e["values"] for e in embeddings], dtype=np.float64)
                            return normalize(arr, norm="l2"), f"gemini/{model_name}"
                    except Exception:
                        continue
    except Exception:
        return None, None
    return None, None


class HybridRetriever:
    """Combines Okapi BM25 + Dense Cosine Vector Similarity using Reciprocal Rank Fusion (RRF)."""

    def __init__(self, rrf_k: int = 60) -> None:
        self.rrf_k = rrf_k
        self.chunks: list[Chunk] = []
        self.bm25 = BM25Index(k1=1.5, b=0.75)
        self.local_dense = LocalDenseIndex(max_components=96)
        self._ext_cache_key: Optional[str] = None
        self._ext_matrix: Optional[np.ndarray] = None
        self._ext_backend_name: Optional[str] = None

    def index(self, chunks: list[Chunk]) -> None:
        self.chunks = list(chunks)
        texts = [c.text for c in self.chunks]
        self.bm25.fit(texts)
        self.local_dense.fit(texts)
        self._ext_cache_key = None
        self._ext_matrix = None
        self._ext_backend_name = None

    def sample_document_chunks(
        self,
        allowed_doc_ids: Optional[set[str]] = None,
        max_chunks: int = 8,
    ) -> list[RetrievalHit]:
        """Select evenly spaced representative chunks across target document(s) for holistic analysis/summaries."""
        candidates = [
            c for c in self.chunks
            if allowed_doc_ids is None or c.doc_id in allowed_doc_ids
        ]
        if not candidates:
            return []

        # Skip tiny heading-only chunks when substantive body chunks exist
        substantive = [c for c in candidates if len(c.text.strip()) >= 90]
        if substantive:
            candidates = substantive

        if len(candidates) <= max_chunks:
            chosen = candidates
        else:
            # Always include first and last chunks + evenly spaced middle sections
            indices = np.linspace(0, len(candidates) - 1, num=max_chunks, dtype=int)
            seen: set[int] = set()
            chosen = []
            for idx in indices:
                i = int(idx)
                if i not in seen:
                    seen.add(i)
                    chosen.append(candidates[i])

        hits: list[RetrievalHit] = []
        for pos, chunk in enumerate(chosen, start=1):
            hits.append(
                RetrievalHit(
                    rank=pos,
                    citation_index=pos,
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    filename=chunk.filename,
                    page=chunk.page,
                    text=chunk.text,
                    rrf_score=round(1.0 / (self.rrf_k + pos), 5),
                    bm25_score=0.0,
                    dense_score=1.0,
                    bm25_rank=None,
                    dense_rank=pos,
                    matched_terms=[],
                )
            )
        return hits

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        mode: Literal["hybrid", "dense", "bm25"] = "hybrid",
        dense_weight: float = 0.55,
        provider: Literal["local", "openai", "gemini", "ai_gateway"] = "local",
        api_key: Optional[str] = None,
        allowed_doc_ids: Optional[set[str]] = None,
    ) -> tuple[list[RetrievalHit], float, str]:
        if not self.chunks:
            return [], 0.0, "local-tfidf-lsa"

        bm25_scores, q_tokens = self.bm25.score(query)
        embedding_backend = "local-lsa-cosine" if self.local_dense.use_svd else "local-tfidf-cosine"
        dense_scores: Optional[np.ndarray] = None

        if provider in ("openai", "gemini") and api_key:
            cache_sig = f"{provider}:{len(self.chunks)}:{self.chunks[0].chunk_id}:{self.chunks[-1].chunk_id}"
            if self._ext_cache_key != cache_sig or self._ext_matrix is None:
                mat, backend_name = _fetch_external_embeddings([c.text for c in self.chunks], provider, api_key)
                if mat is not None:
                    self._ext_matrix = mat
                    self._ext_cache_key = cache_sig
                    self._ext_backend_name = backend_name
            if self._ext_matrix is not None:
                q_mat, _ = _fetch_external_embeddings([query], provider, api_key)
                if q_mat is not None:
                    dense_scores = np.clip((self._ext_matrix @ q_mat.T).ravel(), 0.0, 1.0)
                    embedding_backend = self._ext_backend_name or embedding_backend

        if dense_scores is None:
            dense_scores = self.local_dense.score(query)

        n = len(self.chunks)
        allowed_indices = [
            i for i in range(n)
            if allowed_doc_ids is None or self.chunks[i].doc_id in allowed_doc_ids
        ]
        if not allowed_indices:
            return [], 0.0, embedding_backend

        allowed_set = set(allowed_indices)
        bm25_order = [int(i) for i in np.argsort(-bm25_scores) if int(i) in allowed_set]
        dense_order = [int(i) for i in np.argsort(-dense_scores) if int(i) in allowed_set]

        bm25_ranks: dict[int, int] = {}
        for rank_idx, doc_idx in enumerate(bm25_order, start=1):
            if bm25_scores[doc_idx] > 0:
                bm25_ranks[doc_idx] = rank_idx

        dense_ranks: dict[int, int] = {}
        for rank_idx, doc_idx in enumerate(dense_order, start=1):
            if dense_scores[doc_idx] > 0:
                dense_ranks[doc_idx] = rank_idx

        bm25_weight = 1.0 - dense_weight
        combined_scores: dict[int, float] = {}

        for i in allowed_indices:
            b_rank = bm25_ranks.get(i)
            d_rank = dense_ranks.get(i)
            if mode == "bm25":
                combined_scores[i] = float(bm25_scores[i])
            elif mode == "dense":
                combined_scores[i] = float(dense_scores[i])
            else:
                rrf = 0.0
                if d_rank is not None:
                    rrf += dense_weight / (self.rrf_k + d_rank)
                if b_rank is not None:
                    rrf += bm25_weight / (self.rrf_k + b_rank)
                combined_scores[i] = rrf

        final_order = sorted(allowed_indices, key=lambda i: combined_scores[i], reverse=True)[:top_k]

        best_dense = max(float(dense_scores[i]) for i in allowed_indices)
        best_bm25 = max(float(bm25_scores[i]) for i in allowed_indices)
        top_idx = final_order[0]
        top_chunk_tokens = set(tokenize(self.chunks[top_idx].text))
        q_set = set(q_tokens)
        term_coverage = (len(q_set & top_chunk_tokens) / len(q_set)) if q_set else 0.0
        bm25_norm = min(1.0, best_bm25 / 6.0)

        if mode == "bm25":
            confidence = 0.55 * term_coverage + 0.45 * bm25_norm
        elif mode == "dense":
            confidence = 0.75 * best_dense + 0.25 * term_coverage
        else:
            confidence = 0.45 * best_dense + 0.35 * term_coverage + 0.20 * bm25_norm

        # Guard against LSA/TF-IDF single-token false positives (e.g. matching only "Q4" out of a 7-word out-of-scope query)
        if embedding_backend.startswith("local-") and len(q_set) >= 3:
            matched_count = len(q_set & top_chunk_tokens)
            if matched_count <= 1 and term_coverage < 0.25:
                confidence *= 0.22
            elif term_coverage < 0.24:
                confidence *= (term_coverage / 0.24) ** 1.5

        confidence = round(float(np.clip(confidence, 0.0, 1.0)), 4)

        hits: list[RetrievalHit] = []
        for pos, i in enumerate(final_order, start=1):
            chunk = self.chunks[i]
            chunk_terms = set(tokenize(chunk.text))
            matched = sorted(q_set & chunk_terms)
            hits.append(
                RetrievalHit(
                    rank=pos,
                    citation_index=pos,
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    filename=chunk.filename,
                    page=chunk.page,
                    text=chunk.text,
                    rrf_score=round(float(combined_scores[i]), 5),
                    bm25_score=round(float(bm25_scores[i]), 4),
                    dense_score=round(float(dense_scores[i]), 4),
                    bm25_rank=bm25_ranks.get(i),
                    dense_rank=dense_ranks.get(i),
                    matched_terms=matched[:12],
                )
            )

        return hits, confidence, embedding_backend

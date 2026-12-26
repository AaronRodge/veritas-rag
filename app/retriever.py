from __future__ import annotations

import difflib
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
    "for", "from", "get", "give", "got", "had", "has", "have", "he", "her",
    "here", "him", "his", "how", "i", "if", "in", "into", "is", "it", "its",
    "just", "know", "let", "like", "make", "me", "more", "most", "much", "my",
    "no", "not", "now", "of", "on", "only", "or", "other", "our", "out",
    "please", "really", "say", "see", "she", "should", "show", "so", "some",
    "tell", "than", "that", "the", "their", "them", "then", "there", "these",
    "they", "thing", "this", "those", "to", "too", "us", "very", "want", "was",
    "we", "well", "were", "what", "when", "where", "which", "who", "why",
    "will", "with", "would", "you", "your",
}

QUERY_META_STOPWORDS = {
    "doc", "docs", "document", "documents", "file", "files", "pdf", "pdfs",
    "page", "pages", "text", "content", "contents", "number", "numnber",
    "explain", "explanation", "describe", "answer", "question", "detail",
    "details", "info", "information", "simply", "short", "brief", "briefly",
    "resume", "cv", "person", "candidate", "mention", "mentioned", "mentions",
    "listed", "list", "include", "included", "includes", "say", "says",
    "stated", "state", "written", "write", "find", "check", "verify",
    "many", "much", "count", "total", "give", "provide",
}

# Universal concept synonym bridge so natural-language queries ("where did X study", "past jobs",
# "tech stack", "contact", "how much does it cost") reliably retrieve matching sections even in zero-key mode.
CONCEPT_GROUPS: list[tuple[set[str], list[str]]] = [
    (
        {
            "study", "studied", "studying", "studies", "school", "schools", "college",
            "university", "universities", "uni", "graduate", "graduated", "graduating",
            "graduation", "degree", "degrees", "major", "bachelor", "bachelors",
            "master", "masters", "phd", "academic", "gpa", "campus", "course",
            "student", "education", "educational", "institute", "alma", "studied",
        },
        [
            "education", "university", "institute", "college", "technology",
            "degree", "bachelor", "graduation", "expected", "gpa",
            "scholarship", "academic", "science", "major", "school",
        ],
    ),
    (
        {
            "work", "worked", "working", "works", "job", "jobs", "career",
            "employer", "employers", "intern", "interned", "internship",
            "internships", "role", "roles", "position", "positions",
            "employment", "experience", "experienced", "background", "employed",
        },
        [
            "experience", "engineering", "intern", "engineer", "contractor",
            "freelance", "specialist", "company", "remote", "role", "employment",
        ],
    ),
    (
        {
            "skill", "skills", "skilled", "tech", "stack", "tool", "tools",
            "coding", "code", "programming", "language", "languages", "framework",
            "frameworks", "library", "libraries", "proficient", "expertise",
            "technologies", "technology", "capable", "abilities",
        },
        [
            "skills", "technical", "python", "sql", "pandas", "numpy",
            "scikit-learn", "react", "javascript", "typescript", "frameworks",
            "tools", "aws", "git", "vercel", "analytics", "automation",
        ],
    ),
    (
        {
            "project", "projects", "built", "build", "building", "create",
            "created", "made", "develop", "developed", "portfolio", "app",
            "apps", "application", "platform", "thesis", "demo", "shipped",
        },
        [
            "projects", "selected", "engineered", "built", "deployed",
            "platform", "portfolio", "demo", "stack", "system", "github",
        ],
    ),
    (
        {
            "contact", "reach", "email", "mail", "phone", "mobile", "call",
            "live", "lives", "living", "based", "location", "city", "country",
            "address", "github", "linkedin", "website", "timezone", "utc",
        },
        [
            "email", "gmail", "phone", "mobile", "remote", "location",
            "portfolio", "github", "linkedin", "utc", "contact", "address",
        ],
    ),
    (
        {
            "award", "awards", "cert", "certs", "certificate", "certificates",
            "certification", "certifications", "honor", "honors", "scholarship",
            "achievement", "achievements", "credential", "credentials", "license",
        },
        [
            "certifications", "certification", "scholarship", "recipient",
            "award", "honors", "aws", "pmi", "credential", "institute",
        ],
    ),
    (
        {
            "cost", "costs", "price", "prices", "pricing", "fee", "fees",
            "subscription", "plan", "plans", "tier", "tiers", "billing", "billed",
        },
        [
            "pricing", "plans", "commercial", "starter", "growth", "enterprise",
            "month", "annually", "billed", "tier", "quota",
        ],
    ),
    (
        {
            "privacy", "private", "secure", "security", "protect", "protected",
            "pii", "anonymize", "anonymized", "encrypt", "encrypted", "encryption",
            "auth", "authentication", "login", "retention", "audit",
        },
        [
            "security", "privacy", "pii", "anonymized", "sha-256", "tls",
            "oauth", "jwt", "rbac", "retention", "audit", "governance",
        ],
    ),
    (
        {
            "error", "errors", "code", "codes", "timeout", "outage", "incident",
            "runbook", "rollback", "failure", "fails", "fail", "latency", "sla",
        },
        [
            "error", "codes", "incident", "runbook", "timeout", "rollback",
            "latency", "sla", "milliseconds", "p95", "p99", "5xx",
        ],
    ),
    (
        {
            "revenue", "sales", "turnover", "bookings", "arr", "mrr", "income",
            "margin", "ebitda", "roi", "financial", "financials", "earnings",
        },
        [
            "revenue", "sales", "income", "profit", "margin", "ebitda",
            "arr", "mrr", "total", "quarter", "growth", "bookings",
        ],
    ),
    (
        {
            "expense", "expenses", "spend", "spending", "opex", "capex",
            "budget", "payroll", "overhead", "burn", "cogs",
        },
        [
            "expense", "expenses", "cost", "costs", "budget", "spend",
            "opex", "payroll", "overhead", "total", "department",
        ],
    ),
    (
        {
            "contract", "agreement", "clause", "clauses", "termination",
            "terminate", "renewal", "renew", "liability", "indemnity", "nda",
            "confidentiality", "payment", "invoice", "invoices", "terms",
            "deadline", "penalty", "obligation", "obligations", "warranty",
        },
        [
            "contract", "agreement", "clause", "termination", "renewal",
            "liability", "indemnity", "confidentiality", "payment", "invoice",
            "terms", "notice", "days", "penalty", "governing", "warranty",
        ],
    ),
]


def stem_token(tok: str) -> str:
    """Lightweight, safe English suffix stemmer preserving technical identifiers and short acronyms."""
    if len(tok) <= 4 or "_" in tok or any(ch.isdigit() for ch in tok) or "." in tok:
        return tok
    if tok.endswith("ies") and len(tok) > 5:
        return tok[:-3] + "y"
    if tok.endswith("ied") and len(tok) > 5:
        return tok[:-3] + "y"
    if tok.endswith("ing") and len(tok) > 6:
        base = tok[:-3]
        if base.endswith(("tt", "nn", "pp", "rr", "dd", "gg", "mm")):
            base = base[:-1]
        return base
    if tok.endswith("ed") and len(tok) > 5:
        base = tok[:-2]
        if base.endswith(("tt", "nn", "pp", "rr", "dd", "gg", "mm")):
            base = base[:-1]
        return base
    if tok.endswith("es") and len(tok) > 5 and tok[-3] in ("s", "x", "z", "h"):
        return tok[:-2]
    if tok.endswith("s") and not tok.endswith("ss") and len(tok) > 4:
        return tok[:-1]
    return tok


def tokenize(text: str, strip_meta: bool = False) -> list[str]:
    raw = re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_\-\.]*[a-zA-Z0-9]|[a-zA-Z0-9]", text.lower())
    blocked = STOPWORDS | QUERY_META_STOPWORDS if strip_meta else STOPWORDS
    return [tok for tok in raw if len(tok) > 1 and tok not in blocked]


def _fuzzy_correct_tokens(tokens: list[str], vocabulary: set[str]) -> tuple[list[str], dict[str, str]]:
    """
    Rescue misspellings (e.g. 'pythn' -> 'python', 'experiance' -> 'experience', 'universty' -> 'university')
    against the corpus vocabulary + known concept triggers without mutating out-of-scope domain words.
    """
    if not vocabulary:
        return tokens, {}

    all_triggers: set[str] = set()
    for triggers, _ in CONCEPT_GROUPS:
        all_triggers |= triggers
    search_vocab = list(vocabulary | all_triggers)

    corrected: list[str] = []
    replacements: dict[str, str] = {}
    for tok in tokens:
        if (
            tok in vocabulary
            or tok in all_triggers
            or stem_token(tok) in vocabulary
            or len(tok) < 5
            or any(ch.isdigit() for ch in tok)
            or "_" in tok
        ):
            corrected.append(tok)
            continue
        # High cutoff (0.82) prevents false matches like 'profit' -> 'profile' or 'pizza' -> anything
        matches = difflib.get_close_matches(tok, search_vocab, n=1, cutoff=0.82)
        if matches and abs(len(matches[0]) - len(tok)) <= 2 and matches[0][0] == tok[0]:
            corrected.append(matches[0])
            replacements[tok] = matches[0]
        else:
            corrected.append(tok)
    return corrected, replacements


def expand_query_terms(
    query: str,
    entity_tokens: Optional[set[str]] = None,
    vocabulary: Optional[set[str]] = None,
) -> tuple[dict[str, float], list[str], set[str]]:
    """
    Build weighted query term map combining:
    - Exact tokens (with fuzzy typo rescue & filename-entity downweighting when topic terms exist)
    - Morphological stems (weight 0.85)
    - Concept synonym bridges (weight 0.52) so natural paraphrases hit Rank 1
    Returns (term_weights, core_query_tokens, expanded_only_tokens).
    """
    raw_tokens = tokenize(query, strip_meta=True) or tokenize(query, strip_meta=False)
    if vocabulary:
        raw_tokens, _ = _fuzzy_correct_tokens(raw_tokens, vocabulary)

    entity_set = entity_tokens or set()
    non_entity_tokens = [t for t in raw_tokens if t not in entity_set]
    downweight_entities = bool(entity_set and non_entity_tokens)

    weights: dict[str, float] = {}
    expanded_only: set[str] = set()

    for tok in raw_tokens:
        base_w = 0.18 if (downweight_entities and tok in entity_set) else 1.0
        weights[tok] = max(weights.get(tok, 0.0), base_w)
        st = stem_token(tok)
        if st != tok:
            weights[st] = max(weights.get(st, 0.0), base_w * 0.85)

    trigger_pool = set(non_entity_tokens if downweight_entities else raw_tokens)
    trigger_pool |= {stem_token(t) for t in trigger_pool}
    for triggers, synonyms in CONCEPT_GROUPS:
        if trigger_pool & triggers:
            for syn in synonyms:
                if syn not in weights:
                    weights[syn] = 0.52
                    expanded_only.add(syn)
                st_syn = stem_token(syn)
                if st_syn != syn and st_syn not in weights:
                    weights[st_syn] = 0.45
                    expanded_only.add(st_syn)

    return weights, sorted(set(raw_tokens)), expanded_only


class BM25Index:
    """Pure Python/NumPy Okapi BM25 retriever (k1=1.5, b=0.75) with fuzzy typo rescue & concept-weighted queries."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_freqs: Counter[str] = Counter()
        self.term_freqs: list[Counter[str]] = []
        self.doc_lens: np.ndarray = np.array([], dtype=np.float64)
        self.avgdl: float = 0.0
        self.num_docs: int = 0
        self.vocabulary: set[str] = set()

    def fit(self, texts: list[str]) -> None:
        self.doc_freqs = Counter()
        self.term_freqs = []
        lengths: list[int] = []
        vocab: set[str] = set()

        for text in texts:
            tokens = tokenize(text)
            augmented = list(tokens)
            for tok in tokens:
                vocab.add(tok)
                st = stem_token(tok)
                if st != tok:
                    augmented.append(st)
                    vocab.add(st)
            tf = Counter(augmented)
            self.term_freqs.append(tf)
            lengths.append(len(tokens))
            for term in tf.keys():
                self.doc_freqs[term] += 1

        self.vocabulary = vocab
        self.num_docs = len(texts)
        self.doc_lens = np.array(lengths, dtype=np.float64) if lengths else np.array([], dtype=np.float64)
        self.avgdl = float(np.mean(self.doc_lens)) if self.num_docs > 0 and np.sum(self.doc_lens) > 0 else 1.0

    def score(
        self,
        query: str,
        entity_tokens: Optional[set[str]] = None,
    ) -> tuple[np.ndarray, list[str], dict[str, float], set[str]]:
        if self.num_docs == 0:
            return np.array([], dtype=np.float64), [], {}, set()

        term_weights, core_tokens, expanded_only = expand_query_terms(
            query,
            entity_tokens=entity_tokens,
            vocabulary=self.vocabulary,
        )
        scores = np.zeros(self.num_docs, dtype=np.float64)
        if not term_weights:
            return scores, [], {}, set()

        for term, weight in term_weights.items():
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
                scores[i] += weight * idf * ((tf * (self.k1 + 1.0)) / denom)

        return scores, core_tokens, term_weights, expanded_only


class LocalDenseIndex:
    """Zero-dependency dense semantic index blending sublinear Word TF-IDF/LSA + Subword Char N-Gram Cosine."""

    def __init__(self, max_components: int = 96) -> None:
        self.max_components = max_components
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.svd: Optional[TruncatedSVD] = None
        self.doc_matrix: Optional[np.ndarray] = None
        self.char_vectorizer: Optional[TfidfVectorizer] = None
        self.char_matrix: Optional[np.ndarray] = None
        self.use_svd: bool = False

    def fit(self, texts: list[str]) -> None:
        if not texts:
            self.doc_matrix = None
            self.char_matrix = None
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

        # Subword character n-gram index handles morphological variants, compound tokens, and typos cleanly
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            max_features=12000,
        )
        c_mat = self.char_vectorizer.fit_transform(texts)
        self.char_matrix = normalize(c_mat, norm="l2")

    def score(self, query: str, term_weights: Optional[dict[str, float]] = None) -> np.ndarray:
        if self.vectorizer is None or self.doc_matrix is None:
            return np.array([], dtype=np.float64)

        if term_weights:
            weighted_words: list[str] = []
            for tok, w in term_weights.items():
                if w >= 0.9:
                    weighted_words.extend([tok, tok, tok])
                elif w >= 0.45:
                    weighted_words.append(tok)
            effective_query = " ".join(weighted_words) if weighted_words else query
        else:
            cleaned_tokens = tokenize(query, strip_meta=True)
            effective_query = " ".join(cleaned_tokens) if cleaned_tokens else query

        q_tfidf = self.vectorizer.transform([effective_query])
        if self.use_svd and self.svd is not None:
            q_vec = self.svd.transform(q_tfidf)
        else:
            q_vec = q_tfidf.toarray()

        norm = float(np.linalg.norm(q_vec))
        if norm == 0.0:
            word_sims = np.zeros(self.doc_matrix.shape[0], dtype=np.float64)
        else:
            q_vec = q_vec / norm
            word_sims = np.clip((self.doc_matrix @ q_vec.T).ravel(), 0.0, 1.0)

        if self.char_vectorizer is not None and self.char_matrix is not None:
            q_char = self.char_vectorizer.transform([effective_query])
            q_char_norm = normalize(q_char, norm="l2")
            char_sims = np.clip((self.char_matrix @ q_char_norm.T).toarray().ravel(), 0.0, 1.0)
            # Only blend mild subword similarity (8%) where word similarity already exists so OOV traps never get false char-ngram inflation
            has_word_signal = (word_sims > 0.01).astype(np.float64)
            return np.clip(0.92 * word_sims + 0.08 * char_sims * has_word_signal, 0.0, 1.0)

        return word_sims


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
    """2-Stage Hybrid Retriever: Stage 1 (Okapi BM25 + Word/Char Dense + RRF k=60) + Stage 2 Multi-Signal Reranker."""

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

    def _infer_subject_entity_tokens(self, allowed_doc_ids: Optional[set[str]]) -> set[str]:
        """Identify subject-name tokens from filenames of scoped docs (e.g. a resume's owner name)."""
        scoped = [c for c in self.chunks if allowed_doc_ids is None or c.doc_id in allowed_doc_ids]
        if not scoped:
            return set()
        filenames = {c.filename for c in scoped}
        entity_tokens: set[str] = set()
        for fname in filenames:
            stem_name = re.sub(r"\.[a-zA-Z0-9]+$", "", fname)
            for tok in re.findall(r"[a-zA-Z]{3,}", stem_name.lower()):
                if tok not in STOPWORDS and tok not in QUERY_META_STOPWORDS and tok not in {
                    "mlops", "architecture", "rag", "system", "design", "security", "data",
                    "policy", "handbook", "demo", "upload", "guide", "spec", "notes", "report",
                }:
                    entity_tokens.add(tok)
        return entity_tokens

    def _rerank_candidates(
        self,
        candidate_indices: list[int],
        base_scores: dict[int, float],
        query: str,
        core_tokens: list[str],
        term_weights: dict[str, float],
        expanded_only: set[str],
    ) -> list[int]:
        """Stage-2 multi-signal reranker boosting exact phrase hits, rare identifiers, and section alignment."""
        if len(candidate_indices) <= 1:
            return candidate_indices

        q_lower = query.lower()
        # Extract meaningful contiguous 2-word phrases from query
        q_words = [w for w in re.findall(r"[a-z0-9_\-\.]+", q_lower) if len(w) > 1 and w not in STOPWORDS]
        phrases = [f"{q_words[i]} {q_words[i + 1]}" for i in range(len(q_words) - 1)]
        rare_tokens = {
            t for t in core_tokens
            if "_" in t or any(ch.isdigit() for ch in t) or (len(t) <= 4 and t.upper() in query)
        }

        max_base = max((base_scores[i] for i in candidate_indices), default=1.0) or 1.0
        reranked: list[tuple[float, int]] = []

        for idx in candidate_indices:
            chunk = self.chunks[idx]
            text_lower = chunk.text.lower()
            first_line = chunk.text.splitlines()[0].lower() if chunk.text else ""
            c_tokens = set(tokenize(chunk.text))
            c_all = c_tokens | {stem_token(t) for t in c_tokens}

            norm_base = base_scores[idx] / max_base

            # Signal 1: Exact bigram phrase match
            phrase_hits = sum(1 for p in phrases if p in text_lower)
            phrase_bonus = min(0.20, 0.10 * phrase_hits)

            # Signal 2: Rare identifier / error-code / metric exact hit
            rare_bonus = 0.22 * (len(rare_tokens & c_all) / len(rare_tokens)) if rare_tokens else 0.0

            # Signal 3: Section header alignment (only for substantive chunks >= 90 chars)
            header_bonus = 0.0
            if len(chunk.text.strip()) >= 90:
                head_tokens = set(tokenize(first_line)) | {stem_token(t) for t in tokenize(first_line)}
                head_weight = sum(w for t, w in term_weights.items() if t in head_tokens)
                header_bonus = min(0.16, 0.12 * head_weight)

            # Signal 4: Distinct non-entity core concept coverage
            topic_tokens = [t for t in core_tokens if term_weights.get(t, 0.0) >= 0.5]
            direct_cov = (
                sum(1 for t in topic_tokens if t in c_all or stem_token(t) in c_all) / max(1, len(topic_tokens))
                if topic_tokens
                else 0.0
            )
            syn_cov = 0.08 if (expanded_only & c_all and len(chunk.text.strip()) >= 90) else 0.0

            final_score = (1.35 * norm_base) + phrase_bonus + rare_bonus + header_bonus + (0.18 * direct_cov) + syn_cov
            reranked.append((final_score, idx))

        reranked.sort(key=lambda x: x[0], reverse=True)
        return [idx for _, idx in reranked]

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

        substantive = [c for c in candidates if len(c.text.strip()) >= 90]
        if substantive:
            candidates = substantive

        if len(candidates) <= max_chunks:
            chosen = candidates
        else:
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

        entity_tokens = self._infer_subject_entity_tokens(allowed_doc_ids)
        bm25_scores, core_tokens, term_weights, expanded_only = self.bm25.score(query, entity_tokens=entity_tokens)
        embedding_backend = "local-lsa-char-cosine" if self.local_dense.use_svd else "local-tfidf-char-cosine"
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
            dense_scores = self.local_dense.score(query, term_weights=term_weights)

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

        # Stage 1 shortlist -> Stage 2 multi-signal reranker
        pool_size = max(top_k * 2, 8)
        stage1_order = sorted(allowed_indices, key=lambda i: combined_scores[i], reverse=True)[:pool_size]
        reranked_order = self._rerank_candidates(
            candidate_indices=stage1_order,
            base_scores=combined_scores,
            query=query,
            core_tokens=core_tokens,
            term_weights=term_weights,
            expanded_only=expanded_only,
        )
        final_order = reranked_order[:top_k]

        best_dense = max(float(dense_scores[i]) for i in allowed_indices)
        best_bm25 = max(float(bm25_scores[i]) for i in allowed_indices)
        top_idx = final_order[0]
        top_chunk_tokens = set(tokenize(self.chunks[top_idx].text))
        top_chunk_stems = {stem_token(t) for t in top_chunk_tokens}
        top_chunk_all = top_chunk_tokens | top_chunk_stems

        q_set = set(core_tokens)
        direct_matched = {t for t in q_set if t in top_chunk_all or stem_token(t) in top_chunk_all}
        syn_matched = expanded_only & top_chunk_all

        effective_hits = len(direct_matched) + (1 if syn_matched else 0)
        term_coverage = min(1.0, effective_hits / max(1, len(q_set)))
        bm25_norm = min(1.0, best_bm25 / 6.0)

        if mode == "bm25":
            confidence = 0.55 * term_coverage + 0.45 * bm25_norm
        elif mode == "dense":
            confidence = 0.75 * best_dense + 0.25 * term_coverage
        else:
            confidence = 0.45 * best_dense + 0.35 * term_coverage + 0.20 * bm25_norm

        # Guard against single-token or subword false positives on out-of-scope queries
        if embedding_backend.startswith("local-") and len(q_set) >= 2:
            if not syn_matched and len(direct_matched) == 0:
                confidence *= 0.15
            elif not syn_matched and len(q_set) >= 3:
                if len(direct_matched) <= 1 and term_coverage < 0.25:
                    confidence *= 0.22
                elif term_coverage < 0.24:
                    confidence *= (term_coverage / 0.24) ** 1.5
            elif syn_matched and len(direct_matched) == 0 and len(syn_matched) < 2 and len(q_set) >= 5:
                confidence *= 0.30

        confidence = round(float(np.clip(confidence, 0.0, 1.0)), 4)

        highlight_pool = set(term_weights.keys())
        hits: list[RetrievalHit] = []
        for pos, i in enumerate(final_order, start=1):
            chunk = self.chunks[i]
            chunk_terms = set(tokenize(chunk.text))
            matched = sorted(t for t in chunk_terms if t in highlight_pool or stem_token(t) in highlight_pool)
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

from __future__ import annotations

import re
from typing import Literal, Optional

import httpx

from app.retriever import tokenize
from app.schemas import RetrievalHit


SYSTEM_PROMPT = (
    "You are VeritasRAG, a strict grounded-knowledge assistant. "
    "Answer the user's question ONLY using facts from the provided numbered context chunks. "
    "Cite every claim inline using bracket numbers like [1] or [2]. "
    "If the context does not contain enough evidence to answer accurately, respond exactly with: "
    "'Insufficient grounded evidence in the indexed documents to answer this question.' "
    "Be concise, precise, and technical."
)


def _split_sentences(text: str) -> list[str]:
    # Strip markdown headings / bullet markers gently while keeping readable facts
    lines = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or set(line) <= {"-", "=", "|", " "}:
            continue
        line = re.sub(r"^[-*•]\s+", "", line)
        line = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
        lines.append(line)
    joined = " ".join(lines)
    sents = re.split(r"(?<=[.!?])\s+", joined)
    return [s.strip() for s in sents if len(s.strip()) >= 24]


def _local_grounded_synthesis(query: str, hits: list[RetrievalHit]) -> tuple[str, float]:
    """Zero-key deterministic grounded synthesizer with exact inline [n] citations."""
    q_terms = set(tokenize(query))
    scored_candidates: list[tuple[float, int, str]] = []
    seen_norm: set[str] = set()

    for hit in hits:
        sentences = _split_sentences(hit.text)
        for sent in sentences:
            # Skip overlap-clipped fragments starting mid-sentence
            if sent[0].islower():
                continue
            norm_key = re.sub(r"\W+", "", sent.lower())[:60]
            if norm_key in seen_norm:
                continue
            s_terms = set(tokenize(sent))
            if not s_terms:
                continue
            overlap = len(q_terms & s_terms)
            if overlap == 0:
                continue
            coverage = overlap / max(1, len(q_terms))
            density = overlap / max(1, len(s_terms))
            rank_bonus = 1.0 / (1.0 + 0.30 * (hit.rank - 1))
            numeric_bonus = 0.08 if re.search(r"\d", sent) else 0.0
            score = (0.58 * coverage + 0.24 * density + numeric_bonus) * rank_bonus + (0.18 * hit.dense_score)
            scored_candidates.append((score, hit.citation_index, sent))
            seen_norm.add(norm_key)

    scored_candidates.sort(key=lambda x: x[0], reverse=True)
    selected = scored_candidates[:3]

    if not selected:
        first = hits[0]
        snippet = first.text[:320].strip()
        return f"{snippet} [{first.citation_index}]", 1.0

    lines: list[str] = []
    for _, cite_idx, sent in selected:
        clean_sent = sent.rstrip(".")
        lines.append(f"- {clean_sent}. [{cite_idx}]")

    answer = "Based on the retrieved documents:\n\n" + "\n".join(lines)
    return answer, 1.0


def _compute_grounding_score(answer: str, hits: list[RetrievalHit]) -> float:
    """Measure % of substantive answer sentences with valid inline citations & lexical support."""
    valid_cites = {str(h.citation_index) for h in hits}
    hit_tokens_by_cite = {str(h.citation_index): set(tokenize(h.text)) for h in hits}

    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+|\n+", answer)
        if len(s.strip()) >= 20 and not s.strip().lower().startswith("based on the retrieved")
    ]
    if not sentences:
        return 1.0

    supported = 0
    for sent in sentences:
        cited = re.findall(r"\[(\d+)\]", sent)
        valid_found = [c for c in cited if c in valid_cites]
        if not valid_found:
            continue
        s_toks = set(tokenize(sent))
        ctx_toks: set[str] = set()
        for c in valid_found:
            ctx_toks |= hit_tokens_by_cite.get(c, set())
        overlap = len(s_toks & ctx_toks) / max(1, len(s_toks))
        if overlap >= 0.28:
            supported += 1

    return round(supported / len(sentences), 4)


def _call_external_llm(
    query: str,
    hits: list[RetrievalHit],
    provider: Literal["openai", "gemini"],
    api_key: str,
) -> Optional[str]:
    context_blocks = [
        f"[{h.citation_index}] Source: {h.filename} (Page {h.page}, Chunk {h.chunk_id})\n{h.text}"
        for h in hits
    ]
    user_prompt = (
        "CONTEXT:\n"
        + "\n\n---\n\n".join(context_blocks)
        + f"\n\nQUESTION:\n{query}\n\nRespond concisely with inline [n] citations."
    )
    try:
        with httpx.Client(timeout=25.0) as client:
            if provider == "openai":
                resp = client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={
                        "model": "gpt-4o-mini",
                        "temperature": 0.1,
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": user_prompt},
                        ],
                    },
                )
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"].strip()

            if provider == "gemini":
                resp = client.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}",
                    json={
                        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                        "generationConfig": {"temperature": 0.1},
                    },
                )
                resp.raise_for_status()
                return resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception:
        return None
    return None


def synthesize_answer(
    query: str,
    hits: list[RetrievalHit],
    confidence: float,
    min_confidence: float,
    provider: Literal["local", "openai", "gemini"] = "local",
    api_key: Optional[str] = None,
) -> tuple[str, bool, Optional[str], float, str]:
    """Generate a citation-grounded answer or abstain cleanly when evidence is insufficient."""
    if not hits or confidence < min_confidence:
        reason = (
            f"Top retrieval confidence ({confidence:.2f}) fell below guardrail threshold ({min_confidence:.2f}). "
            "Abstaining to prevent hallucination."
        )
        answer = (
            "Insufficient grounded evidence in the indexed documents to answer this question reliably. "
            "Upload a relevant document or lower the confidence threshold to inspect weak matches."
        )
        return answer, True, reason, 1.0, "abstention-guardrail"

    if provider in ("openai", "gemini") and api_key:
        llm_out = _call_external_llm(query, hits, provider, api_key)
        if llm_out:
            abstained = "insufficient grounded evidence" in llm_out.lower()
            grounding = 1.0 if abstained else _compute_grounding_score(llm_out, hits)
            model_tag = "openai/gpt-4o-mini" if provider == "openai" else "gemini/gemini-2.5-flash"
            return llm_out, abstained, ("LLM abstained due to missing context" if abstained else None), grounding, model_tag

    answer, grounding = _local_grounded_synthesis(query, hits)
    return answer, False, None, grounding, "local-extractive-grounded"

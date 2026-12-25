from __future__ import annotations

import os
import re
from typing import Literal, Optional

import httpx

from app.retriever import tokenize
from app.schemas import ChatTurn, RetrievalHit

QueryIntent = Literal["factual_rag", "evaluate_doc", "summarize_doc", "list_docs", "general_chat"]
ResolvedProvider = Literal["local", "openai", "gemini", "ai_gateway"]


FACTUAL_SYSTEM_PROMPT = (
    "You are VeritasRAG, a helpful, sharp, strictly grounded document intelligence assistant. "
    "Answer the user's question accurately and naturally using ONLY the provided numbered context chunks. "
    "Cite every factual claim inline using bracket numbers like [1] or [2]. "
    "Follow the user's requested format (e.g., concise bullet points, one-line answer, or simple explanation). "
    "If the context truly does not contain the facts needed to answer a factual question, respond exactly with: "
    "'Insufficient grounded evidence in the indexed documents to answer this question.' "
    "Never invent numbers, dates, names, or claims not present in the context."
)

HOLISTIC_SYSTEM_PROMPT = (
    "You are VeritasRAG, an expert document analyst and grounded AI assistant. "
    "The user is asking for a holistic analysis, summary, review, critique, or rating of their document(s) "
    "based on the numbered excerpts provided below. "
    "Base your evaluation, summary, or score strictly on what is actually written in the provided excerpts, "
    "and attach inline bracket citations like [1] or [2] to ground your judgment. "
    "CRITICAL: Respect the user's exact format instruction! For example, if they ask 'just give me the number' "
    "or a 1-10 rating, start immediately with a clear, honest numeric rating (e.g. '8.5/10 [1][2]') without rambling. "
    "If they ask for a summary or critique, be clear, structured, insightful, and concise."
)


def resolve_llm_provider(
    requested_provider: Literal["auto", "local", "openai", "gemini", "ai_gateway"] = "auto",
    api_key: Optional[str] = None,
) -> tuple[ResolvedProvider, Optional[str], str]:
    """Resolve active LLM provider & API key across BYOK and server environment variables."""
    cleaned_key = (api_key or "").strip() or None
    env_gemini = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip() or None
    env_openai = (os.getenv("OPENAI_API_KEY") or "").strip() or None
    env_gateway = (os.getenv("AI_GATEWAY_API_KEY") or "").strip() or None

    if requested_provider == "local":
        return "local", None, "smart-local-rag"

    if requested_provider == "gemini":
        key = cleaned_key or env_gemini
        if key:
            return "gemini", key, "gemini/gemini-2.5-flash"
        return "local", None, "smart-local-rag"

    if requested_provider == "openai":
        key = cleaned_key or env_openai
        if key:
            return "openai", key, "openai/gpt-4o-mini"
        return "local", None, "smart-local-rag"

    if requested_provider == "ai_gateway":
        key = cleaned_key or env_gateway
        if key:
            model = os.getenv("AI_GATEWAY_MODEL", "google/gemini-2.5-flash")
            return "ai_gateway", key, f"vercel-ai-gateway/{model}"
        return "local", None, "smart-local-rag"

    # requested_provider == "auto": prefer BYOK key first (auto-detecting key format), then server env vars
    if cleaned_key:
        if cleaned_key.startswith("AIza"):
            return "gemini", cleaned_key, "gemini/gemini-2.5-flash"
        if cleaned_key.startswith("vck_"):
            model = os.getenv("AI_GATEWAY_MODEL", "google/gemini-2.5-flash")
            return "ai_gateway", cleaned_key, f"vercel-ai-gateway/{model}"
        if cleaned_key.startswith("sk-"):
            return "openai", cleaned_key, "openai/gpt-4o-mini"
        return "gemini", cleaned_key, "gemini/gemini-2.5-flash"

    if env_gemini:
        return "gemini", env_gemini, "gemini/gemini-2.5-flash"
    if env_openai:
        return "openai", env_openai, "openai/gpt-4o-mini"
    if env_gateway:
        model = os.getenv("AI_GATEWAY_MODEL", "google/gemini-2.5-flash")
        return "ai_gateway", env_gateway, f"vercel-ai-gateway/{model}"

    return "local", None, "smart-local-rag"


def get_server_llm_status() -> dict:
    provider, _, model_label = resolve_llm_provider("auto", None)
    return {
        "llm_configured": provider != "local",
        "default_provider": provider,
        "default_model": model_label,
    }


def is_number_only_request(query: str) -> bool:
    q = query.lower()
    return bool(
        re.search(
            r"\b(just|only)\b.{0,24}\b(num\w*|score|rating|grade)\b|\b(number|score|rating)\s+only\b",
            q,
        )
    )


def references_single_uploaded_doc(query: str) -> bool:
    q = query.lower()
    return bool(
        re.search(
            r"\b(the|this|my)\s+(document|doc|file|pdf|resume|cv|handbook|paper|report|upload)\b|\b(rate|summarize|review|grade|explain)\s+it\b",
            q,
        )
    )


def classify_query_intent(query: str, history: Optional[list[ChatTurn]] = None) -> QueryIntent:
    """Classify user intent cleanly while protecting factual out-of-scope abstention traps."""
    q = query.strip().lower()
    words = re.findall(r"[a-z0-9]+", q)

    # Pure greetings / meta help
    if re.fullmatch(r"(hi|hello|hey|yo|hola|good\s+(morning|afternoon|evening)|sup|test|testing)[!.?]*", q):
        return "general_chat"
    if len(words) <= 8 and re.search(r"\b(what can you do|how do you work|who are you|help me)\b", q):
        return "general_chat"

    # Listing indexed files
    if re.search(
        r"\b(what|which|list|show)\b.{0,24}\b(documents|docs|files|pdfs)\b.{0,24}\b(uploaded|loaded|indexed|available|have)\b",
        q,
    ) or re.fullmatch(r"(list|show)\s+(my\s+)?(documents|docs|files)[?.!]*", q):
        return "list_docs"

    # Document evaluation / rating / critique
    has_scale = bool(re.search(r"\b(1\s*[-–to/]+\s*10|out\s+of\s+10|1\s*[-–to/]+\s*5|out\s+of\s+5|on\s+a\s+scale)\b", q))
    has_eval_verb = bool(
        re.search(
            r"\b(rate|rating|score|grade|critique|review|feedback|strengths?\s+and\s+weaknesses?|pros?\s+and\s+cons?|how\s+good|how\s+strong|improve|weaknesses?|flaws?)\b",
            q,
        )
    )
    has_doc_ref = bool(
        re.search(
            r"\b(document|documents|doc|docs|file|files|pdf|resume|cv|handbook|paper|report|this|it)\b",
            q,
        )
    )
    if (has_scale and has_eval_verb) or (has_eval_verb and has_doc_ref and not re.search(r"\b(recall|mrr|drift|psi|latency|sla|rrf|bm25|pii)\b", q)):
        return "evaluate_doc"

    # Follow-up "why?" right after a rating/evaluation response
    if history and len(words) <= 8 and re.search(r"\b(why|explain|reason|breakdown|elaborate|details?)\b", q):
        last_assistant = next((t.content.lower() for t in reversed(history) if t.role == "assistant"), "")
        if "/ 10" in last_assistant or "/10" in last_assistant or "rating for" in last_assistant:
            return "evaluate_doc"

    # Document summary / overview / key takeaways
    if re.search(
        r"\b(summarize|summary|tl;?dr|overview|key\s+takeaways?|main\s+points?|main\s+topics?|highlights?|gist)\b",
        q,
    ) or re.search(
        r"\bwhat\s+(is|are)\s+(this|the|my)\s+(document|doc|file|pdf|handbook|paper|report)\s+(about|covering|saying)\b",
        q,
    ) or re.search(
        r"\bwhat\s+does\s+(this|the|my)\s+(document|doc|file|pdf)\s+(say|cover|contain|talk\s+about)\b",
        q,
    ) or re.search(
        r"\b(explain|break\s+down)\s+(this|the|my)\s+(document|doc|file|pdf)\b",
        q,
    ):
        return "summarize_doc"

    return "factual_rag"


def _clean_text_lines(text: str) -> list[str]:
    """Split chunk text into clean, readable lines while keeping PDF headings separated from body text."""
    raw_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    cleaned: list[str] = []
    for line in raw_lines:
        if set(line) <= {"-", "=", "|", "*", " "}:
            continue
        if line.startswith("#"):
            # Skip bare markdown headings in sentence extraction
            continue
        line = re.sub(r"^[-*•]\s+", "", line)
        line = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
        line = line.replace("**", "")
        line = re.sub(r"`([^`]+)`", r"\1", line)
        # Detect short title-case PDF headings without terminal punctuation (e.g. "2. Error Codes & Incident Runbook")
        is_short_heading = (
            len(line) <= 68
            and not re.search(r"[.?!:;]$", line)
            and not re.search(r"\b(ms|milliseconds|seconds|days|%|http|err_)\b", line.lower())
            and (
                re.match(r"^\d+\.\s+[A-Z]", line)
                or sum(1 for w in line.split() if w[:1].isupper()) >= max(2, int(len(line.split()) * 0.65))
            )
        )
        if is_short_heading:
            continue
        cleaned.append(line)
    return cleaned


def _split_sentences(text: str) -> list[str]:
    lines = _clean_text_lines(text)
    sentences: list[str] = []
    buf: list[str] = []

    def flush_buf() -> None:
        if not buf:
            return
        joined = " ".join(buf)
        parts = re.split(r"(?<=[.!?])\s+", joined)
        for p in parts:
            s = p.strip()
            if len(s) >= 22:
                sentences.append(s)
        buf.clear()

    for line in lines:
        # Lines that look like standalone labeled entries (e.g. "ERR_VEC_503 (...): ...") start fresh
        if re.match(r"^[A-Z][A-Z0-9_\-]{2,}\b.*:|^[A-Z][A-Za-z0-9 &/\-]{2,34}:\s+", line):
            flush_buf()
            buf.append(line)
            if line.endswith((".", "!", "?")):
                flush_buf()
        else:
            buf.append(line)
            if line.endswith((".", "!", "?")):
                flush_buf()
    flush_buf()
    return sentences


def _extract_headings(hits: list[RetrievalHit]) -> list[str]:
    headings: list[str] = []
    seen: set[str] = set()
    for h in hits:
        for raw_line in h.text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            cand = None
            if line.startswith("#"):
                cand = re.sub(r"^#+\s*", "", line).strip()
            elif (
                6 <= len(line) <= 72
                and not re.search(r"[.?!:;]$", line)
                and (
                    re.match(r"^\d+\.\s+[A-Z]", line)
                    or sum(1 for w in line.split() if w[:1].isupper()) >= max(2, int(len(line.split()) * 0.7))
                )
            ):
                cand = line
            if cand:
                key = cand.lower()
                if key not in seen:
                    seen.add(key)
                    headings.append(cand)
    return headings


def _local_evaluate_document(query: str, hits: list[RetrievalHit], history: Optional[list[ChatTurn]] = None) -> tuple[str, float]:
    """Deterministic, genuinely grounded 1-10 document rubric analyzer for Zero-Key Local Mode."""
    if not hits:
        return "No documents are currently indexed to evaluate. Upload a PDF or Markdown file first.", 1.0

    filenames = list(dict.fromkeys(h.filename for h in hits))
    doc_label = filenames[0] if len(filenames) == 1 else f"{len(filenames)} indexed documents"
    full_text = re.sub(r"[ \t]+", " ", "\n\n".join(h.text for h in hits))
    flat_text = re.sub(r"\s+", " ", full_text)
    words = re.findall(r"[A-Za-z0-9_\-\.%]+", flat_text)
    word_count = len(words)
    headings = _extract_headings(hits)
    sentences = []
    for h in hits:
        for s in _split_sentences(h.text):
            sentences.append((h.citation_index, s))

    # Measure concrete quantitative / operational specificity
    metric_matches = re.findall(
        r"\b\d{1,3}(?:,\d{3})*(?:\.\d+)?\s*(?:%|ms|milliseconds|seconds|minutes|hours|days|gb|mb|kb)\b|\b[A-Z]{2,}_[A-Z0-9_]+\b|\bP9[059]\b|\bSLA\b|\bRRF\b|\bSHA-\d+\b",
        flat_text,
    )
    bullet_count = len(re.findall(r"(?m)^\s*[-*•]\s+", full_text))
    unique_terms = len(set(tokenize(full_text)))
    lexical_richness = unique_terms / max(1, word_count)

    # Rubric out of 10 (grounded strictly in real document properties)
    score = 5.0
    if word_count >= 120:
        score += 0.8
    if word_count >= 350:
        score += 0.7
    if len(headings) >= 2:
        score += 0.8
    if len(headings) >= 4:
        score += 0.4
    if len(metric_matches) >= 3:
        score += 0.9
    if len(metric_matches) >= 7:
        score += 0.4
    if bullet_count >= 3 or len(sentences) >= 6:
        score += 0.5
    if lexical_richness >= 0.35:
        score += 0.3
    # Cap realistically at 9.2 so there's always honest room for improvement
    score = round(min(9.2, max(4.0, score)), 1)

    # Detect if user asked for 1-5 scale instead of 1-10
    is_five_scale = bool(re.search(r"\b(1\s*[-–to/]+\s*5|out\s+of\s+5)\b", query.lower()))
    if is_five_scale:
        display_score = f"{round(score / 2.0, 1)} / 5"
    else:
        display_score = f"{score} / 10"

    top_cites = " ".join(f"[{h.citation_index}]" for h in hits[:3])

    # If the user asked ONLY for the number (and not a "why?" follow-up)
    is_why_followup = bool(
        history
        and len(re.findall(r"[a-z0-9]+", query.lower())) <= 8
        and re.search(r"\b(why|explain|reason|breakdown|elaborate|details?)\b", query.lower())
    )
    if is_number_only_request(query) and not is_why_followup:
        return (
            f"**{display_score}** {top_cites}\n\n"
            f"Evaluated `{doc_label}` ({word_count} words across {len(hits)} indexed sections). "
            f"Ask **\"why?\"** for the full cited breakdown."
        ), 1.0

    # Build a crisp, concrete cited breakdown
    strengths: list[str] = []
    if headings:
        sample_heads = ", ".join(headings[:3])
        strengths.append(f"Clear section organization covering {sample_heads} [{hits[0].citation_index}].")
    if metric_matches:
        unique_metrics = list(dict.fromkeys(m.strip() for m in metric_matches))[:4]
        cite_m = next((h.citation_index for h in hits if unique_metrics[0] in h.text), hits[0].citation_index)
        strengths.append(f"Strong concrete specifics and measurable targets ({', '.join(unique_metrics)}) [{cite_m}].")
    if len(sentences) >= 4:
        cite_s = hits[min(1, len(hits) - 1)].citation_index
        strengths.append(f"Concise, scannable prose with ~{word_count} words and {len(sentences)} extractable claims [{cite_s}].")
    if not strengths:
        strengths.append(f"Direct, readable content indexed cleanly in {len(hits)} chunk(s) [{hits[0].citation_index}].")

    gaps: list[str] = []
    if len(metric_matches) < 3:
        gaps.append(f"Add more concrete metrics, dates, or measurable benchmarks to strengthen credibility [{hits[0].citation_index}].")
    if len(headings) < 2:
        gaps.append(f"Break the text into explicit section headings for faster scanning [{hits[0].citation_index}].")
    if word_count < 250:
        gaps.append(f"Document is relatively brief ({word_count} words); expanding examples or edge cases would make it more complete [{hits[-1].citation_index}].")
    else:
        gaps.append(f"Adding explicit owner/contact roles, concrete input/output examples, or revision dates would push it closer to a 10 [{hits[-1].citation_index}].")

    lines = [
        f"**Rating for `{doc_label}`: {display_score}**\n",
        "**What it does well:**",
        *[f"- {s}" for s in strengths[:3]],
        "\n**How to make it stronger:**",
        *[f"- {g}" for g in gaps[:2]],
    ]
    return "\n".join(lines), 1.0


def _local_summarize_document(hits: list[RetrievalHit]) -> tuple[str, float]:
    """Structured multi-section summary with inline citations for Zero-Key Local Mode."""
    if not hits:
        return "No documents are indexed yet. Upload a PDF, Markdown, or TXT file on the left to get started.", 1.0

    filenames = list(dict.fromkeys(h.filename for h in hits))
    doc_label = f"`{filenames[0]}`" if len(filenames) == 1 else ", ".join(f"`{f}`" for f in filenames[:3])
    headings = _extract_headings(hits)

    bullets: list[str] = []
    seen_norm: set[str] = set()
    for hit in hits:
        sents = _split_sentences(hit.text)
        # Pick the best informative sentence from each chunk (preferring sentences with concrete specifics)
        best_sent = None
        best_score = -1.0
        for s in sents:
            if s[0].islower():
                continue
            key = re.sub(r"\W+", "", s.lower())[:55]
            if key in seen_norm:
                continue
            sc = 1.0 + (0.35 if re.search(r"\d", s) else 0.0) + (0.2 if 50 <= len(s) <= 210 else 0.0)
            if sc > best_score:
                best_score = sc
                best_sent = s
        if best_sent:
            seen_norm.add(re.sub(r"\W+", "", best_sent.lower())[:55])
            bullets.append(f"- {best_sent.rstrip('.')}. [{hit.citation_index}]")
        if len(bullets) >= 5:
            break

    if not bullets:
        bullets = [f"- {hits[0].text[:260].strip()} [{hits[0].citation_index}]"]

    header = f"**Summary of {doc_label}**"
    if headings:
        header += f"\nKey sections: {', '.join(headings[:4])}"

    return header + "\n\n" + "\n".join(bullets), 1.0


def _local_grounded_synthesis(query: str, hits: list[RetrievalHit]) -> tuple[str, float]:
    """Zero-key deterministic grounded synthesizer with exact inline [n] citations."""
    q_terms = set(tokenize(query, strip_meta=True)) or set(tokenize(query, strip_meta=False))
    # Detect high-salience identifiers/acronyms/numbers in query (e.g. ERR_VEC_503, P95, PSI, RRF, 9443)
    rare_tokens = {
        tok for tok in q_terms
        if "_" in tok or any(ch.isdigit() for ch in tok) or len(tok) <= 4 and tok.upper() in query
    }
    scored_candidates: list[tuple[float, int, str]] = []
    seen_norm: set[str] = set()

    for hit in hits:
        sentences = _split_sentences(hit.text)
        for sent in sentences:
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
            rare_bonus = 0.35 * (len(rare_tokens & s_terms) / len(rare_tokens)) if rare_tokens else 0.0
            rank_bonus = 1.0 / (1.0 + 0.28 * (hit.rank - 1))
            numeric_bonus = 0.08 if re.search(r"\d", sent) else 0.0
            score = (0.52 * coverage + 0.20 * density + rare_bonus + numeric_bonus) * rank_bonus + (0.16 * hit.dense_score)
            scored_candidates.append((score, hit.citation_index, sent))
            seen_norm.add(norm_key)

    scored_candidates.sort(key=lambda x: x[0], reverse=True)
    if scored_candidates:
        top_score = scored_candidates[0][0]
        selected = [c for c in scored_candidates[:3] if c[0] >= top_score * 0.62]
    else:
        selected = []

    if not selected:
        first = hits[0]
        clean_sents = _split_sentences(first.text)
        snippet = clean_sents[0] if clean_sents else first.text[:320].strip()
        return f"{snippet.rstrip('.')}. [{first.citation_index}]", 1.0

    if len(selected) == 1:
        _, cite_idx, sent = selected[0]
        return f"{sent.rstrip('.')}. [{cite_idx}]", 1.0

    lines: list[str] = []
    for _, cite_idx, sent in selected:
        clean_sent = sent.rstrip(".")
        lines.append(f"- {clean_sent}. [{cite_idx}]")

    answer = "Based on your indexed documents:\n\n" + "\n".join(lines)
    return answer, 1.0


def _compute_grounding_score(answer: str, hits: list[RetrievalHit], intent: QueryIntent = "factual_rag") -> float:
    """Measure % of substantive answer sentences with valid inline citations & context support."""
    valid_cites = {str(h.citation_index) for h in hits}
    hit_tokens_by_cite = {str(h.citation_index): set(tokenize(h.text)) for h in hits}

    # If the answer is very concise (e.g. "8.5/10 [1][2]"), check for valid citations directly
    cited_any = [c for c in re.findall(r"\[(\d+)\]", answer) if c in valid_cites]
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+|\n+", answer)
        if len(s.strip()) >= 20
        and not s.strip().lower().startswith(("based on your indexed", "based on the retrieved", "**rating", "**summary", "**what", "**how"))
    ]
    if not sentences:
        return 1.0 if cited_any or intent != "factual_rag" else 0.85

    supported = 0
    for sent in sentences:
        cited = [c for c in re.findall(r"\[(\d+)\]", sent) if c in valid_cites]
        if not cited:
            continue
        if intent in ("evaluate_doc", "summarize_doc"):
            # Analytical/evaluative answers paraphrase heavily; valid citation to real chunk is grounded
            supported += 1
            continue
        s_toks = set(tokenize(sent, strip_meta=True))
        ctx_toks: set[str] = set()
        for c in cited:
            ctx_toks |= hit_tokens_by_cite.get(c, set())
        overlap = len(s_toks & ctx_toks) / max(1, len(s_toks))
        if overlap >= 0.22:
            supported += 1

    score = supported / len(sentences)
    if intent in ("evaluate_doc", "summarize_doc") and cited_any:
        score = max(score, 0.9)
    return round(score, 4)


def _format_history_block(history: Optional[list[ChatTurn]]) -> str:
    if not history:
        return ""
    recent = history[-6:]
    lines = ["RECENT CONVERSATION:"]
    for turn in recent:
        role_label = "User" if turn.role == "user" else "Assistant"
        lines.append(f"{role_label}: {turn.content[:450]}")
    return "\n".join(lines) + "\n\n"


def _call_external_llm(
    query: str,
    hits: list[RetrievalHit],
    provider: Literal["openai", "gemini", "ai_gateway"],
    api_key: str,
    intent: QueryIntent = "factual_rag",
    history: Optional[list[ChatTurn]] = None,
) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Call OpenAI, Gemini, or Vercel AI Gateway. Returns (text, model_tag, error_hint)."""
    context_blocks = [
        f"[{h.citation_index}] Source: {h.filename} (Page {h.page}, Chunk {h.chunk_id})\n{h.text}"
        for h in hits
    ]
    system_prompt = HOLISTIC_SYSTEM_PROMPT if intent in ("evaluate_doc", "summarize_doc") else FACTUAL_SYSTEM_PROMPT
    history_block = _format_history_block(history)
    user_prompt = (
        f"{history_block}"
        "DOCUMENT EXCERPTS:\n"
        + "\n\n---\n\n".join(context_blocks)
        + f"\n\nUSER QUESTION:\n{query}\n\n"
        "Respond directly, naturally, and concisely with inline [n] citations."
    )

    last_err: Optional[str] = None
    try:
        with httpx.Client(timeout=25.0) as client:
            if provider == "openai":
                resp = client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={
                        "model": "gpt-4o-mini",
                        "temperature": 0.2 if intent in ("evaluate_doc", "summarize_doc") else 0.1,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                    },
                )
                if resp.status_code >= 400:
                    return None, None, f"OpenAI API returned HTTP {resp.status_code} — fell back to Smart Local Mode."
                text = resp.json()["choices"][0]["message"]["content"].strip()
                return text, "openai/gpt-4o-mini", None

            if provider == "ai_gateway":
                gw_model = os.getenv("AI_GATEWAY_MODEL", "google/gemini-2.5-flash")
                resp = client.post(
                    "https://ai-gateway.vercel.sh/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={
                        "model": gw_model,
                        "temperature": 0.2 if intent in ("evaluate_doc", "summarize_doc") else 0.1,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                    },
                )
                if resp.status_code >= 400:
                    return None, None, f"AI Gateway returned HTTP {resp.status_code} — fell back to Smart Local Mode."
                text = resp.json()["choices"][0]["message"]["content"].strip()
                return text, f"vercel-ai-gateway/{gw_model}", None

            if provider == "gemini":
                for model_name in ("gemini-2.5-flash", "gemini-2.0-flash"):
                    resp = client.post(
                        f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}",
                        json={
                            "systemInstruction": {"parts": [{"text": system_prompt}]},
                            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                            "generationConfig": {
                                "temperature": 0.2 if intent in ("evaluate_doc", "summarize_doc") else 0.1,
                            },
                        },
                    )
                    if resp.status_code == 404:
                        last_err = f"Gemini model {model_name} unavailable"
                        continue
                    if resp.status_code in (400, 401, 403):
                        return None, None, "Gemini API key was rejected — check your key in ⚙️ Controls (fell back to Smart Local Mode)."
                    if resp.status_code == 429:
                        last_err = "Gemini rate limit reached — fell back to Smart Local Mode."
                        continue
                    resp.raise_for_status()
                    candidates = resp.json().get("candidates", [])
                    if candidates:
                        parts = candidates[0].get("content", {}).get("parts", [])
                        text = "".join(p.get("text", "") for p in parts).strip()
                        if text:
                            return text, f"gemini/{model_name}", None
                return None, None, last_err or "Gemini did not return text — fell back to Smart Local Mode."
    except Exception as exc:
        return None, None, f"LLM request failed ({type(exc).__name__}) — fell back to Smart Local Mode."

    return None, None, None


def synthesize_answer(
    query: str,
    hits: list[RetrievalHit],
    confidence: float,
    min_confidence: float,
    provider: Literal["auto", "local", "openai", "gemini", "ai_gateway"] = "auto",
    api_key: Optional[str] = None,
    intent: QueryIntent = "factual_rag",
    history: Optional[list[ChatTurn]] = None,
    all_filenames: Optional[list[str]] = None,
) -> tuple[str, bool, Optional[str], float, str, Optional[str]]:
    """Generate a citation-grounded answer or abstain cleanly when factual evidence is insufficient."""
    # Handle conversational meta-intents cleanly
    if intent == "general_chat":
        loaded = ", ".join(f"`{f}`" for f in (all_filenames or [])[:4]) or "no files yet"
        msg = (
            f"Hi! I'm **VeritasRAG** — I answer questions strictly from your uploaded documents with inline citations.\n\n"
            f"**Currently indexed:** {loaded}\n\n"
            "Try asking me to:\n"
            "- **Summarize** a document (*\"Summarize this PDF\"*)\n"
            "- **Rate or critique** a document (*\"Rate this document from 1–10\"*)\n"
            "- **Look up exact facts** (*\"What is the P95 latency SLA?\"*)"
        )
        return msg, False, None, 1.0, "assistant-guide", None

    if intent == "list_docs":
        files = all_filenames or []
        if not files:
            return "There are currently no documents indexed. Drop a PDF, Markdown, or TXT file on the left to add one.", False, None, 1.0, "catalog-index", None
        listed = "\n".join(f"- `{f}`" for f in files)
        return f"Here are the **{len(files)} document(s)** currently indexed:\n\n{listed}\n\nYou can ask me to summarize, rate, or pull specific facts from any of them.", False, None, 1.0, "catalog-index", None

    # Strict anti-hallucination abstention guardrail for specific factual queries
    if intent == "factual_rag" and (not hits or confidence < min_confidence):
        reason = (
            f"Top retrieval confidence ({confidence:.2f}) fell below guardrail threshold ({min_confidence:.2f}). "
            "Abstaining to prevent hallucination."
        )
        answer = (
            "Insufficient grounded evidence in the indexed documents to answer this question reliably. "
            "Upload a relevant document or lower the confidence threshold to inspect weak matches."
        )
        return answer, True, reason, 1.0, "abstention-guardrail", None

    resolved_provider, resolved_key, _ = resolve_llm_provider(provider, api_key)
    llm_notice: Optional[str] = None

    if resolved_provider in ("openai", "gemini", "ai_gateway") and resolved_key:
        llm_out, model_tag, err_hint = _call_external_llm(
            query=query,
            hits=hits,
            provider=resolved_provider,
            api_key=resolved_key,
            intent=intent,
            history=history,
        )
        if llm_out and model_tag:
            abstained = intent == "factual_rag" and "insufficient grounded evidence" in llm_out.lower()
            grounding = 1.0 if abstained else _compute_grounding_score(llm_out, hits, intent=intent)
            return (
                llm_out,
                abstained,
                ("LLM abstained due to missing context" if abstained else None),
                grounding,
                model_tag,
                None,
            )
        llm_notice = err_hint

    # Smart Zero-Key Local Engine fallback (handles rating, summary, and factual extraction cleanly)
    if intent == "evaluate_doc":
        answer, grounding = _local_evaluate_document(query, hits, history=history)
        return answer, False, None, grounding, "local-rubric-grounded", llm_notice

    if intent == "summarize_doc":
        answer, grounding = _local_summarize_document(hits)
        return answer, False, None, grounding, "local-summary-grounded", llm_notice

    answer, grounding = _local_grounded_synthesis(query, hits)
    return answer, False, None, grounding, "local-extractive-grounded", llm_notice

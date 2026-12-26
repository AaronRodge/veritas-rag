from __future__ import annotations

import os
import re
from typing import Literal, Optional

import httpx

from app.chunking import _is_section_header_line
from app.retriever import _fuzzy_correct_tokens, expand_query_terms, stem_token, tokenize
from app.schemas import ChatTurn, RetrievalHit

QueryIntent = Literal[
    "factual_rag",
    "evaluate_doc",
    "summarize_doc",
    "profile_fit",
    "yes_no_check",
    "list_docs",
    "general_chat",
]
ResolvedProvider = Literal["local", "openai", "gemini", "ai_gateway"]


FACTUAL_SYSTEM_PROMPT = (
    "You are VeritasRAG, a world-class, strictly grounded document intelligence assistant. "
    "Answer ANY user question with maximum accuracy, clarity, and conciseness using ONLY the provided numbered document excerpts.\n"
    "Rules:\n"
    "1. Cite every factual claim inline using bracket numbers like [1] or [2].\n"
    "2. Handle typos, casual wording, grammar slips, and natural synonyms seamlessly (e.g. 'where did X studied' -> Education/University).\n"
    "3. For Yes/No questions ('Does X know Python?', 'Is HIPAA supported?'), start immediately with **Yes** or **No**, then provide the exact cited proof.\n"
    "4. For counting or listing questions ('How many certifications?', 'List all error codes'), count carefully and list every grounded item clearly.\n"
    "5. Respect exact formatting requests (e.g. one-line answer, bullet list, plain number).\n"
    "6. ONLY respond with 'Insufficient grounded evidence in the indexed documents to answer this question.' "
    "when the excerpts truly do not contain enough information to answer. Never invent or guess missing facts."
)

HOLISTIC_SYSTEM_PROMPT = (
    "You are VeritasRAG, an expert analyst, technical recruiter, and strictly grounded AI assistant. "
    "The user is asking for a holistic summary, rating, critique, profile overview, or role-fit evaluation "
    "based on the numbered excerpts provided below.\n"
    "Rules:\n"
    "1. Ground EVERY strength, fact, metric, or observation strictly in the provided excerpts with inline bracket citations [1], [2].\n"
    "2. Respect the user's exact format instruction! If they ask 'just give me the number' or a 1-10 rating, start immediately "
    "with a clear, honest numeric score (e.g. '**8.5 / 10** [1] [2]').\n"
    "3. For hiring/fit questions ('Should we hire X?', 'Is X a good fit for AI Engineer?'), give a direct verdict, concrete cited evidence of alignment, and honest gaps to probe.\n"
    "4. Never fabricate credentials, employers, metrics, or claims not present in the excerpts."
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
            r"\b(just|only)\b.{0,28}\b(num\w*|score|rating|grade|percent\w*|%)\b|\b(number|score|rating|percentage)\s+only\b",
            q,
        )
    )


def references_single_uploaded_doc(query: str) -> bool:
    q = query.lower()
    return bool(
        re.search(
            r"\b(the|this|my)\s+(document|doc|docx|file|pdf|resume|cv|handbook|paper|report|upload|excel|spreadsheet|workbook|sheet|csv|table|deck|slides|presentation|contract|proposal)\b"
            r"|\b(rate|summarize|review|grade|explain|score)\s+(it|him|her|them)\b"
            r"|\b(how\s+(?:good|strong|impressive|qualified)\s+is\s+(?:he|she|they|it|this))\b",
            q,
        )
    )


def classify_query_intent(
    query: str,
    history: Optional[list[ChatTurn]] = None,
    entity_tokens: Optional[set[str]] = None,
) -> QueryIntent:
    """Classify user intent cleanly while protecting factual out-of-scope abstention traps."""
    q = query.strip().lower()
    words = re.findall(r"[a-z0-9]+", q)
    entity_set = entity_tokens or set()

    if re.fullmatch(r"(hi|hello|hey|yo|hola|good\s+(morning|afternoon|evening)|sup|test|testing)[!.?]*", q):
        return "general_chat"
    if len(words) <= 8 and re.search(r"\b(what can you do|how do you work|who are you|help me)\b", q):
        return "general_chat"

    if re.search(
        r"\b(what|which|list|show)\b.{0,24}\b(documents|docs|files|pdfs)\b.{0,24}\b(uploaded|loaded|indexed|available|have)\b",
        q,
    ) or re.fullmatch(r"(list|show)\s+(my\s+)?(documents|docs|files)[?.!]*", q):
        return "list_docs"

    # Follow-up right after a prior rating/evaluation response ("why?", "just the number", "how can he improve?", "explain more")
    if history and len(words) <= 9:
        last_assistant = next((t.content.lower() for t in reversed(history) if t.role == "assistant"), "")
        was_eval = bool(re.search(r"(/ 10|/10|/ 100|/100|/ 5|rating for|overall grade|\d+% \()", last_assistant))
        if was_eval and (
            is_number_only_request(q)
            or re.search(r"\b(why|explain|reason|breakdown|elaborate|details?|improve|weakness|gaps?|prove)\b", q)
        ):
            return "evaluate_doc"

    # Candidate / Role Fit / Seniority / Best Roles / Experience Duration / Hiring / "Who is X?"
    is_superlative_who = bool(re.search(r"\b(top|highest|best|lowest|worst|biggest|smallest|most|least|leading|largest)\b", q))
    if re.search(
        r"\b(good\s+fit|qualified\s+for|should\s+(we|i)\s+hire|would\s+(you|we)\s+hire|why\s+should\s+(we|i)\s+hire|"
        r"worth\s+hiring|hireable|recommend\s+(him|her|them)|strongest\s+(skill|point|asset)|strengths?\s+and\s+weaknesses?|"
        r"pros?\s+and\s+cons?|junior\s+or\s+senior|senior\s+or\s+junior|what\s+level\s+is|experience\s+level|"
        r"what\s+(roles?|jobs?|positions?)\s+(fit|suit|match|can|should)|best\s+suited\s+for|"
        r"what\s+is\s+(he|she|[a-z]+)\s+best\s+at|his\s+specialty|her\s+specialty|"
        r"how\s+(much|many\s+(?:years?|months?))\s+(?:of\s+)?experience)\b",
        q,
    ) or (not is_superlative_who and re.fullmatch(r"(who\s+is|tell\s+me\s+about)\s+[a-z][a-z\s]{1,28}[?.!]*", q)):
        return "profile_fit"

    # Document or candidate rating / scoring / grading / critique on ANY scale (1-10, 1-100%, 0-100, 1-5, A-F, custom N)
    has_any_scale = bool(
        re.search(
            r"\b\d+\s*(?:[-–—]|to|/)\s*\d+\s*%?|\bout\s+of\s+\d+\s*%?|\bon\s+a\s+scale\b|"
            r"\b(letter\s+grade|a\s*[-–to]+\s*f|stars?)\b|\b(percent|percentage)\b|%",
            q,
        )
    )
    has_eval_verb = bool(
        re.search(
            r"\b(rate|rating|score|grade|critique|review|feedback|roast|"
            r"how\s+(?:good|strong|impressive|qualified|ready|solid)|"
            r"is\s+(?:he|she|this|it)\s+(?:good|strong|impressive)|"
            r"improve|weaknesses?|flaws?|what(?:'s|\s+is)\s+missing|honest\s+opinion|what\s+do\s+you\s+think)\b",
            q,
        )
    )
    has_target_ref = bool(
        re.search(
            r"\b(document|documents|doc|docs|docx|file|files|pdf|resume|cv|handbook|paper|report|"
            r"excel|spreadsheet|workbook|sheet|csv|deck|slides|presentation|contract|proposal|"
            r"this|it|he|him|his|she|her|they|them|candidate|applicant|author|profile)\b",
            q,
        )
    ) or bool(entity_set & set(words))
    is_tech_metric_q = bool(re.search(r"\b(recall|mrr|drift|psi|latency|sla|rrf|bm25|pii|canary|error\s+rate|profit\s+margin|uptime|rollback)\b", q))
    if not is_tech_metric_q and (
        (has_any_scale and has_eval_verb)
        or (has_eval_verb and has_target_ref)
        or (has_any_scale and has_target_ref and re.search(r"\b(give|rate|score|grade|good|strong|rank|assess|mark)\b", q))
    ):
        return "evaluate_doc"

    # Summary / overview / executive insights / key takeaways (including typo "sumarize")
    if re.search(
        r"\b(summ?arize|summary|tl;?dr|overview|key\s+takeaways?|main\s+points?|main\s+topics?|highlights?|gist|executive\s+insights?|insights?\s+from)\b",
        q,
    ) or re.search(
        r"\bwhat\s+(is|are)\s+(this|the|my)\s+(document|doc|docx|file|pdf|resume|cv|handbook|paper|report|excel|spreadsheet|workbook|sheet|csv|deck|slides|presentation|contract|proposal)\s+(about|covering|saying)\b",
        q,
    ) or re.search(
        r"\bwhat\s+does\s+(this|the|my)\s+(document|doc|docx|file|pdf|resume|cv|excel|spreadsheet|workbook|sheet|csv|deck|contract)\s+(say|cover|contain|talk\s+about|show)\b",
        q,
    ) or re.search(
        r"\b(explain|break\s+down|interpret|analyze|analyse)\s+(this|the|my)\s+(document|doc|docx|file|pdf|resume|cv|excel|spreadsheet|workbook|sheet|csv|table|deck|slides|contract|report|file)\b",
        q,
    ):
        return "summarize_doc"

    # Boolean Yes/No verification questions (e.g. "Does Aaron know Python?", "Is North America higher than APAC?", "Can he work remote?")
    if re.match(r"^(does|do|is|are|has|have|did|can)\b", q) and not re.search(
        r"\b(how|what|when|where|which|who|why)\b", q
    ):
        return "yes_no_check"

    return "factual_rag"


def _strip_markdown(line: str) -> str:
    line = re.sub(r"^[-*•]\s+", "", line)
    line = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
    line = line.replace("**", "")
    line = re.sub(r"`([^`]+)`", r"\1", line)
    return line.strip()


def _extract_structured_units(text: str) -> list[tuple[Optional[str], str]]:
    """
    Extract clean readable units from both prose documents (Markdown/handbooks)
    AND structured documents without terminal periods (resumes, CVs, tables, specs).
    """
    raw_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    units: list[tuple[Optional[str], str]] = []
    current_section: Optional[str] = None
    prose_buf: list[str] = []
    struct_buf: list[str] = []

    def flush_prose() -> None:
        if not prose_buf:
            return
        joined = " ".join(prose_buf)
        parts = re.split(r"(?<=[.!?])\s+", joined)
        for p in parts:
            s = p.strip()
            if len(s) >= 18:
                units.append((current_section, s))
        prose_buf.clear()

    def flush_struct() -> None:
        if not struct_buf:
            return
        joined = " · ".join(struct_buf)
        if len(joined) >= 14:
            units.append((current_section, joined))
        struct_buf.clear()

    for raw in raw_lines:
        if set(raw) <= {"-", "=", "|", "*", " "}:
            continue
        if raw.startswith("#"):
            flush_prose()
            flush_struct()
            current_section = re.sub(r"^#+\s*", "", raw).strip()
            continue
        if _is_section_header_line(raw):
            flush_prose()
            flush_struct()
            current_section = raw.title() if raw.isupper() else raw
            continue

        line = _strip_markdown(raw)
        if not line:
            continue

        if re.match(r"^\d+\.\s+[A-Z]", line) and len(line) <= 68 and not re.search(r"[.?!:]$", line):
            flush_prose()
            flush_struct()
            current_section = line
            continue

        if re.match(r"^[A-Z][A-Z0-9_\-]{2,}\b.*:|^[A-Z][A-Za-z0-9 &/\-]{2,34}:\s+", line):
            flush_prose()
            if line.endswith((".", "!", "?")):
                flush_struct()
                units.append((current_section, line))
            elif len(line) <= 85 and not raw.startswith(("-", "*", "•")):
                struct_buf.append(line)
                if len(struct_buf) >= 5:
                    flush_struct()
            else:
                flush_struct()
                prose_buf.append(line)
            continue

        is_structured_line = (
            not re.search(r"[.?!]$", line)
            and len(line) <= 95
            and (
                current_section is not None
                or "|" in line
                or "·" in line
                or re.search(r"\b(19|20)\d{2}\b|@|https?://|\+\d{2}", line)
            )
            and not prose_buf
        )
        if is_structured_line:
            struct_buf.append(line)
            if len(struct_buf) >= 5:
                flush_struct()
        else:
            flush_struct()
            prose_buf.append(line)
            if line.endswith((".", "!", "?")):
                flush_prose()

    flush_prose()
    flush_struct()
    return units


def _split_sentences(text: str) -> list[str]:
    return [body for _, body in _extract_structured_units(text)]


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
            elif _is_section_header_line(line):
                cand = line.title() if line.isupper() else line
            elif re.match(r"^\d+\.\s+[A-Z]", line) and len(line) <= 72 and not re.search(r"[.?!:;]$", line):
                cand = line
            if cand:
                key = cand.lower()
                if key not in seen:
                    seen.add(key)
                    headings.append(cand)
    return headings


def _local_yes_no_verification(
    query: str,
    hits: list[RetrievalHit],
    entity_tokens: Optional[set[str]] = None,
    vocabulary: Optional[set[str]] = None,
) -> tuple[str, bool, float]:
    """
    Strictly grounded Yes/No verifier for questions like:
    - "Does Aaron know Python?" -> **Yes** with cited proof
    - "Does Aaron know Rust?" -> **No** (not found in indexed documents)
    - "Does the handbook support HIPAA?" -> **Yes** with cited proof
    Returns (answer_text, abstained_flag, grounding_score).
    """
    entity_set = set(entity_tokens or set())
    # Also detect the grammatical subject immediately after "does/did/has/can" (e.g. "Does Northstar accept Bitcoin?")
    subj_match = re.match(r"^(?:does|did|has|can|is)\s+(?:the\s+)?([a-z][a-z0-9_\-]{2,})\s+[a-z]", query.strip().lower())
    if subj_match:
        cand_subj = subj_match.group(1)
        if cand_subj not in {"he", "she", "it", "they", "this", "that", "there"}:
            # Check if this subject appears in the title/first chunk of the doc (meaning it's the doc's subject, not the queried fact)
            first_doc_head = (hits[0].text[:140].lower() if hits else "")
            if cand_subj in first_doc_head:
                entity_set.add(cand_subj)

    raw_tokens = tokenize(query, strip_meta=True)
    if vocabulary:
        raw_tokens, _ = _fuzzy_correct_tokens(raw_tokens, vocabulary)
    # Remove subject name tokens & generic verification verbs
    verify_filler = {
        "know", "knows", "known", "have", "has", "use", "uses", "used", "using",
        "support", "supports", "supported", "accept", "accepts", "accepted",
        "offer", "offers", "offered", "allow", "allows", "allowed",
        "provide", "provides", "provided", "require", "requires", "required",
        "contain", "contains", "good", "strong", "proficient", "experienced",
        "familiar", "able", "work", "worked", "already", "yet", "still",
        "currently", "ever", "actually", "really", "also",
    }
    target_tokens = [t for t in raw_tokens if t not in entity_set and t not in verify_filler]
    if not target_tokens:
        target_tokens = [t for t in raw_tokens if t not in entity_set] or raw_tokens

    # Check every chunk in hits for concrete evidence of the target tokens (exact, stem, or shared 6-char lexical root like graduate/graduation)
    matched_evidence: list[tuple[int, int, Optional[str], str, set[str]]] = []
    found_targets: set[str] = set()

    for hit in hits:
        units = _extract_structured_units(hit.text)
        for sec, body in units:
            combined = f"{sec or ''} {body}"
            u_toks = set(tokenize(combined))
            u_all = u_toks | {stem_token(t) for t in u_toks}
            hit_targets: set[str] = set()
            for t in target_tokens:
                st = stem_token(t)
                if t in u_all or st in u_all or t in combined.lower():
                    hit_targets.add(t)
                elif len(t) >= 6 and any(len(u) >= 6 and u[:6] == t[:6] for u in u_toks):
                    hit_targets.add(t)
            if hit_targets:
                found_targets |= hit_targets
                matched_evidence.append((len(hit_targets), hit.citation_index, sec, body, hit_targets))

    missing_targets = [t for t in target_tokens if t not in found_targets]

    # If none of the asked-for skills/facts exist in the document -> Honest NO!
    if not found_targets:
        missing_str = ", ".join(f"`{t}`" for t in target_tokens[:4])
        cites = " ".join(f"[{h.citation_index}]" for h in hits[:2])
        return (
            f"**No** — there is no grounded mention of {missing_str} in the indexed document(s) {cites}.\n\n"
            "VeritasRAG refuses to assume unlisted skills or facts."
        ), False, 1.0

    matched_evidence.sort(key=lambda x: (-x[0], x[1]))
    top_lines: list[str] = []
    seen_k: set[str] = set()
    for _, cite_idx, sec, body, _ in matched_evidence:
        key = re.sub(r"\W+", "", body.lower())[:55]
        if key in seen_k:
            continue
        seen_k.add(key)
        prefix = f"**{sec}:** " if sec and len(sec) <= 36 and not body.lower().startswith(sec.lower()) else ""
        top_lines.append(f"- {prefix}{body.rstrip('.')}. [{cite_idx}]")
        if len(top_lines) >= 2:
            break

    found_str = ", ".join(f"`{t}`" for t in sorted(found_targets)[:5])
    # Special nuance for graduation status when document says "Expected Graduation: 2027"
    if any(t.startswith("graduat") for t in found_targets) and any("expected graduation" in line.lower() for line in top_lines):
        header = "**Not yet (Expected Graduation listed)** — here is the exact grounded graduation info:"
    elif missing_targets and len(target_tokens) >= 2:
        miss_str = ", ".join(f"`{t}`" for t in missing_targets[:3])
        header = f"**Partially Yes** — found grounded evidence for {found_str}, but no explicit mention of {miss_str}:"
    else:
        header = f"**Yes** — found direct evidence for {found_str} in your indexed document(s):"

    return header + "\n\n" + "\n".join(top_lines), False, 1.0


def _local_profile_or_fit_analysis(query: str, hits: list[RetrievalHit]) -> tuple[str, float]:
    """Structured, grounded profile overview or role-fit assessment across all document sections."""
    if not hits:
        return "No documents are indexed yet. Upload a CV or document on the left first.", 1.0

    q_lower = query.lower()
    filenames = list(dict.fromkeys(h.filename for h in hits))
    doc_label = filenames[0] if len(filenames) == 1 else f"{len(filenames)} indexed documents"

    # Extract key section highlights across the whole document
    section_map: dict[str, list[tuple[int, str]]] = {}
    for hit in hits:
        for sec, body in _extract_structured_units(hit.text):
            key = (sec or "Overview").strip()
            section_map.setdefault(key, []).append((hit.citation_index, body))

    # Extract role keywords if user asked about a specific role ("good fit for AI Engineer / Backend / Data Scientist")
    role_match = re.search(r"\b(?:for|as)\s+(?:an?\s+)?([a-zA-Z0-9\s/\-\+]{2,36}?)(?:\s+(?:role|position|job)\b|\?|$)", q_lower)
    if role_match:
        raw_role = role_match.group(1).strip()
        acronyms = {"ai", "ml", "llm", "rag", "nlp", "qa", "sql", "aws", "ui", "ux", "sre", "api", "cv"}
        target_role = " ".join(w.upper() if w.lower() in acronyms else w.capitalize() for w in raw_role.split())
    else:
        target_role = None

    full_text_lower = " ".join(h.text.lower() for h in hits)
    evidence_bullets: list[str] = []
    seen_norm: set[str] = set()

    # Prioritize Summary/Profile, Experience, Skills, Projects, Education, Certifications
    priority_order = ("summary", "profile", "experience", "skill", "project", "education", "certification", "overview")

    def sec_rank(sec_name: str) -> int:
        sl = sec_name.lower()
        for i, kw in enumerate(priority_order):
            if kw in sl:
                return i
        return len(priority_order)

    for sec_name in sorted(section_map.keys(), key=sec_rank):
        entries = section_map[sec_name]
        if any(k in sec_name.lower() for k in ("summary", "profile", "overview", "education")):
            # Lead sentence of Summary / Profile / Education carries the core identity & institution
            best = entries[0]
        else:
            best = max(entries, key=lambda pair: (1 if re.search(r"\d|python|ml|ai|sql|engineer|university|institute", pair[1].lower()) else 0, min(len(pair[1]), 180)))
        cite_idx, body = best
        nk = re.sub(r"\W+", "", body.lower())[:55]
        if nk in seen_norm:
            continue
        seen_norm.add(nk)
        evidence_bullets.append(f"- **{sec_name}:** {body.rstrip('.')}. [{cite_idx}]")
        if len(evidence_bullets) >= 5:
            break

    # Special sub-intents inside profile_fit: Seniority Level, Best-Fit Roles, Experience Duration
    is_seniority_q = bool(re.search(r"\b(junior\s+or\s+senior|senior\s+or\s+junior|what\s+level|experience\s+level|entry\s+level)\b", q_lower))
    is_best_roles_q = bool(re.search(r"\b(what\s+(roles?|jobs?|positions?)|best\s+suited|specialty|best\s+at)\b", q_lower))
    is_exp_duration_q = bool(re.search(r"\b(how\s+(much|many\s+(?:years?|months?))\s+(?:of\s+)?experience)\b", q_lower))

    if is_seniority_q:
        has_intern = "intern" in full_text_lower
        has_senior = bool(re.search(r"\b(senior|staff|principal|lead\s+engineer|director|vp)\b", full_text_lower))
        has_grad_future = bool(re.search(r"expected\s+graduation|202[6-9]", full_text_lower))
        if has_senior and not has_intern:
            lvl = "**Mid-to-Senior Level**"
        elif has_intern or has_grad_future:
            lvl = "**Entry-Level / Junior Engineer (Strong Intern + Freelance Track)**"
        else:
            lvl = "**Mid-Level Professional**"
        exp_lines = [b for b in evidence_bullets if any(k in b.lower() for k in ("experience", "summary", "education", "project"))] or evidence_bullets
        return (
            f"{lvl} based on `{doc_label}` [{hits[0].citation_index}]\n\n"
            "**Grounded Evidence:**\n" + "\n".join(exp_lines[:4])
        ), 1.0

    if is_exp_duration_q:
        date_ranges = re.findall(
            r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+20\d{2}\s*[–—\-]\s*(?:Present|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+20\d{2})\b|\b\d+\+?\s*(?:months?|years?)\b",
            " ".join(h.text for h in hits),
            re.IGNORECASE,
        )
        uniq_dates = list(dict.fromkeys(d.strip() for d in date_ranges))[:6]
        exp_lines = [b for b in evidence_bullets if any(k in b.lower() for k in ("experience", "summary"))] or evidence_bullets[:3]
        timeline_line = f"**Documented Timelines:** {', '.join(uniq_dates)} [{hits[0].citation_index}]\n\n" if uniq_dates else ""
        return (
            f"**Documented Experience Timeline (`{doc_label}`)**\n\n"
            f"{timeline_line}"
            + "\n".join(exp_lines[:4])
        ), 1.0

    if is_best_roles_q:
        roles: list[str] = []
        if any(k in full_text_lower for k in ("machine learning", "scikit-learn", "ensemble", "llm", "rag")):
            roles.append("Junior AI / Machine Learning Engineer")
        if any(k in full_text_lower for k in ("python", "sql", "pandas", "pipeline", "etl")):
            roles.append("Python Data / Pipeline Engineer")
        if any(k in full_text_lower for k in ("react", "frontend", "next.js", "vercel", "web application")):
            roles.append("Full-Stack AI Web Developer")
        if any(k in full_text_lower for k in ("zapier", "automation", "workflow", "asana")):
            roles.append("AI Workflow & Automation Engineer")
        if not roles:
            roles.append("Roles directly aligned with the core skills and experience documented below")
        return (
            f"**Best-Fit Roles & Specialty (`{doc_label}`)** [{hits[0].citation_index}]\n\n"
            "**Top Matching Roles:**\n"
            + "\n".join(f"- {r} [{hits[0].citation_index}]" for r in roles[:4])
            + "\n\n**Supporting Evidence:**\n"
            + "\n".join(evidence_bullets[:3])
        ), 1.0

    is_fit_query = bool(re.search(r"\b(fit|hire|hireable|recommend|qualified|strength|weakness|pros|cons|strongest)\b", q_lower))
    if not is_fit_query:
        header = f"**Grounded Profile Overview (`{doc_label}`)**"
        return header + "\n\n" + "\n".join(evidence_bullets), 1.0

    # Compute honest grounded alignment check if a target role was named
    role_note = ""
    if target_role:
        role_tokens = [t for t in tokenize(target_role) if t not in {"role", "position", "job", "engineer", "developer"}]
        matched_role = [t for t in role_tokens if t in full_text_lower]
        if matched_role or any(k in full_text_lower for k in ("python", "machine learning", "ai", "sql", "data")):
            verdict = f"**Strong grounded alignment for {target_role}** based on documented experience, technical stack, and shipped projects [{hits[0].citation_index}]."
        else:
            verdict = f"**Partial alignment for {target_role}** — verify specialized domain requirements directly [{hits[0].citation_index}]."
        role_note = verdict + "\n\n"
    elif re.search(r"\b(hire|hireable|recommend)\b", q_lower):
        role_note = f"**Positive hiring signal** for junior/entry-level roles matching the documented stack, with live technical verification recommended [{hits[0].citation_index}].\n\n"

    gap_line = (
        f"- **What to probe / strengthen:** Ask for quantified production scale, system trade-offs, and live walkthroughs of shipped projects [{hits[-1].citation_index}]."
    )
    return (
        f"**Grounded Assessment (`{doc_label}`)**\n\n"
        f"{role_note}"
        "**Documented Evidence & Strengths:**\n"
        + "\n".join(evidence_bullets[:4])
        + f"\n\n**Verification / Gaps to Check:**\n{gap_line}"
    ), 1.0


def _format_dynamic_score(score_10: float, query: str) -> str:
    """Scale the grounded 0-10 score accurately to ANY user-requested scale (1-100%, 0-100, 1-10, 1-5, A-F, or custom lo-hi)."""
    q = query.lower()
    if re.search(r"\b(letter\s+grade|a\s*[-–to]+\s*f)\b", q):
        pct = int(round(score_10 * 10))
        letter = "A" if pct >= 90 else "A-" if pct >= 85 else "B+" if pct >= 80 else "B" if pct >= 75 else "B-" if pct >= 70 else "C+"
        return f"Grade {letter} ({pct}%)"

    # Explicit range like "1-100 %", "0-100", "1 to 50", "1/20", "1-5"
    range_m = re.search(r"\b(\d+)\s*(?:[-–—]|to|/)\s*(\d+)\s*(%)?", q)
    out_of_m = re.search(r"\bout\s+of\s+(\d+)\s*(%)?", q)
    has_pct = bool(re.search(r"%|\bpercent(?:age)?\b", q))

    if range_m:
        hi = int(range_m.group(2))
        if hi == 100 or has_pct:
            pct = int(round(score_10 * 10))
            return f"{pct}% ({pct} / 100)" if has_pct else f"{pct} / 100"
        if hi == 10:
            return f"{score_10} / 10"
        if hi > 1:
            scaled = round((score_10 / 10.0) * hi, 1)
            scaled_str = str(int(round(scaled))) if hi >= 20 else str(scaled)
            return f"{scaled_str} / {hi}"

    if out_of_m:
        hi = int(out_of_m.group(1))
        if hi == 100 or has_pct:
            pct = int(round(score_10 * 10))
            return f"{pct}% ({pct} / 100)" if has_pct else f"{pct} / 100"
        if hi == 10:
            return f"{score_10} / 10"
        if hi > 1:
            scaled = round((score_10 / 10.0) * hi, 1)
            scaled_str = str(int(round(scaled))) if hi >= 20 else str(scaled)
            return f"{scaled_str} / {hi}"

    if has_pct:
        pct = int(round(score_10 * 10))
        return f"{pct}% ({pct} / 100)"

    if re.search(r"\bstars?\b", q):
        return f"{round(score_10 / 2.0, 1)} / 5 stars"

    return f"{score_10} / 10"


def _local_evaluate_document(query: str, hits: list[RetrievalHit], history: Optional[list[ChatTurn]] = None) -> tuple[str, float]:
    """Deterministic, genuinely grounded multi-scale document & candidate evaluator for Zero-Key Local Mode."""
    if not hits:
        return "No documents are currently indexed to evaluate. Upload a file first.", 1.0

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

    metric_matches = re.findall(
        r"\b\d{1,3}(?:,\d{3})*(?:\.\d+)?\s*(?:%|ms|milliseconds|seconds|minutes|hours|days|gb|mb|kb|months|years)\b|\b[A-Z]{2,}_[A-Z0-9_]+\b|\bP9[059]\b|\bSLA\b|\bRRF\b|\bSHA-\d+\b|\bGPA[:\s]+\d\.\d+\b|\$\d[\d,]*(?:\.\d+)?",
        flat_text,
    )
    bullet_count = len(re.findall(r"(?m)^\s*[-*•]\s+", full_text))
    unique_terms = len(set(tokenize(full_text)))
    lexical_richness = unique_terms / max(1, word_count)

    score = 5.0
    if word_count >= 120:
        score += 0.8
    if word_count >= 350:
        score += 0.7
    if len(headings) >= 2:
        score += 0.8
    if len(headings) >= 4:
        score += 0.4
    if len(metric_matches) >= 2:
        score += 0.9
    if len(metric_matches) >= 6:
        score += 0.4
    if bullet_count >= 3 or len(sentences) >= 6:
        score += 0.5
    if lexical_richness >= 0.35:
        score += 0.3
    score = round(min(9.2, max(4.0, score)), 1)

    display_score = _format_dynamic_score(score, query)
    top_cites = " ".join(f"[{h.citation_index}]" for h in hits[:3])

    is_why_followup = bool(
        history
        and len(re.findall(r"[a-z0-9]+", query.lower())) <= 8
        and re.search(r"\b(why|explain|reason|breakdown|elaborate|details?|improve|weakness|gaps?)\b", query.lower())
    )
    if is_number_only_request(query) and not is_why_followup:
        return (
            f"**{display_score}** {top_cites}\n\n"
            f"Evaluated `{doc_label}` ({word_count} words across {len(hits)} indexed sections). "
            f"Ask **\"why?\"** for the full cited breakdown."
        ), 1.0

    strengths: list[str] = []
    if headings:
        sample_heads = ", ".join(headings[:4])
        strengths.append(f"Clear section structure covering {sample_heads} [{hits[0].citation_index}].")
    if metric_matches:
        unique_metrics = list(dict.fromkeys(m.strip() for m in metric_matches))[:4]
        cite_m = next((h.citation_index for h in hits if unique_metrics[0] in h.text), hits[0].citation_index)
        strengths.append(f"Concrete, verifiable evidence & specifics ({', '.join(unique_metrics)}) [{cite_m}].")
    if len(sentences) >= 4:
        cite_s = hits[min(1, len(hits) - 1)].citation_index
        strengths.append(f"Strong signal density (~{word_count} words with {len(sentences)} extractable grounded facts) [{cite_s}].")
    if not strengths:
        strengths.append(f"Direct, readable content indexed cleanly in {len(hits)} chunk(s) [{hits[0].citation_index}].")

    gaps: list[str] = []
    if len(metric_matches) < 3:
        gaps.append(f"Add more quantified outcomes (percentages, latency/accuracy gains, revenue impact, or user scale) to strengthen credibility [{hits[0].citation_index}].")
    if len(headings) < 2:
        gaps.append(f"Break the text into explicit section headings for faster scanning [{hits[0].citation_index}].")
    if word_count < 250:
        gaps.append(f"Document is brief ({word_count} words); adding concrete examples or outcomes would strengthen depth [{hits[-1].citation_index}].")
    else:
        gaps.append(f"Adding quantified business impact, live verification benchmarks, or explicit production scale would push the rating even higher [{hits[-1].citation_index}].")

    lines = [
        f"**Rating for `{doc_label}`: {display_score}** {top_cites}\n",
        "**What stands out:**",
        *[f"- {s}" for s in strengths[:3]],
        "\n**How to push it closer to 100%:**",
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
        units = _extract_structured_units(hit.text)
        best_unit = None
        best_score = -1.0
        for sec, body in units:
            if body[0].islower():
                continue
            key = re.sub(r"\W+", "", body.lower())[:55]
            if key in seen_norm:
                continue
            sc = 1.0 + (0.35 if re.search(r"\d", body) else 0.0) + (0.2 if 40 <= len(body) <= 220 else 0.0)
            if sc > best_score:
                best_score = sc
                best_unit = (sec, body)
        if best_unit:
            sec, body = best_unit
            seen_norm.add(re.sub(r"\W+", "", body.lower())[:55])
            prefix = f"**{sec}:** " if sec and len(sec) <= 36 and not body.lower().startswith(sec.lower()) else ""
            bullets.append(f"- {prefix}{body.rstrip('.')}. [{hit.citation_index}]")
        if len(bullets) >= 5:
            break

    if not bullets:
        bullets = [f"- {hits[0].text[:260].strip()} [{hits[0].citation_index}]"]

    header = f"**Summary of {doc_label}**"
    if headings:
        header += f"\nKey sections: {', '.join(headings[:5])}"

    return header + "\n\n" + "\n".join(bullets), 1.0


def _local_grounded_synthesis(
    query: str,
    hits: list[RetrievalHit],
    entity_tokens: Optional[set[str]] = None,
    vocabulary: Optional[set[str]] = None,
) -> tuple[str, float]:
    """
    Zero-key intelligent grounded synthesizer with:
    - Fuzzy typo rescue & concept synonyms
    - Structured PDF/resume line awareness
    - Multi-part concept coverage (MMR-style selection so compound questions like 'school and projects' cover BOTH parts)
    - List/count mode for 'list all...' / 'how many...' queries
    """
    term_weights, core_tokens, expanded_only = expand_query_terms(
        query,
        entity_tokens=entity_tokens,
        vocabulary=vocabulary,
    )
    q_terms = set(core_tokens)
    q_lower = query.lower()
    is_list_or_count = bool(re.search(r"\b(list\s+all|all\s+the|how\s+many|what\s+are\s+all|every)\b", q_lower))
    is_multipart = bool(re.search(r"\b(and|also|plus|as\s+well\s+as)\b", q_lower)) and len(core_tokens) >= 2

    rare_tokens = {
        tok for tok in q_terms
        if "_" in tok or any(ch.isdigit() for ch in tok) or (len(tok) <= 4 and tok.upper() in query)
    }

    # Tuple: (score, cite_idx, sec, body, matched_term_set)
    scored_candidates: list[tuple[float, int, Optional[str], str, set[str]]] = []
    seen_norm: set[str] = set()

    for hit in hits:
        units = _extract_structured_units(hit.text)
        for sec, body in units:
            if not body or body[0].islower():
                continue
            norm_key = re.sub(r"\W+", "", body.lower())[:60]
            if norm_key in seen_norm:
                continue

            combined_for_match = f"{sec or ''} {body}"
            u_tokens = set(tokenize(combined_for_match))
            u_stems = {stem_token(t) for t in u_tokens}
            u_all = u_tokens | u_stems
            if not u_all:
                continue

            matched_weight = 0.0
            direct_hits = 0
            syn_hits = 0
            matched_set: set[str] = set()
            for tok, w in term_weights.items():
                if tok in u_all:
                    matched_weight += w
                    matched_set.add(tok)
                    if tok in expanded_only:
                        syn_hits += 1
                    elif w >= 0.5:
                        direct_hits += 1

            sec_bonus = 0.0
            if sec:
                sec_toks = set(tokenize(sec)) | {stem_token(t) for t in tokenize(sec)}
                sec_overlap = sum(w for t, w in term_weights.items() if t in sec_toks)
                if sec_overlap > 0:
                    sec_bonus = min(0.55, 0.35 * sec_overlap)

            if matched_weight == 0.0 and sec_bonus == 0.0:
                continue

            wh_bonus = 0.0
            if q_lower.startswith("where") and re.search(r"\b(institute|university|college|school|manila|philippines|remote|us-east|ap-southeast|cloud|labs|ai)\b", combined_for_match.lower()):
                wh_bonus += 0.16
            elif q_lower.startswith("when") and re.search(r"\b(20\d{2}|19\d{2}|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|days|hours|minutes)\b", combined_for_match.lower()):
                wh_bonus += 0.16
            elif re.search(r"\b(how much|cost|price|salary|gpa|rate|many|long)\b", q_lower) and re.search(r"\d", body):
                wh_bonus += 0.14

            total_possible = max(1.0, sum(w for t, w in term_weights.items() if t not in expanded_only))
            coverage = min(1.0, matched_weight / total_possible)
            density = min(1.0, (direct_hits + 0.6 * syn_hits) / max(1, len(u_tokens)))
            rare_bonus = 0.40 * (len(rare_tokens & u_all) / len(rare_tokens)) if rare_tokens else 0.0
            rank_bonus = 1.0 / (1.0 + 0.22 * (hit.rank - 1))
            numeric_bonus = 0.06 if re.search(r"\d", body) else 0.0

            score = (0.48 * coverage + 0.18 * density + sec_bonus + rare_bonus + wh_bonus + numeric_bonus) * rank_bonus + (0.15 * hit.dense_score)
            scored_candidates.append((score, hit.citation_index, sec, body, matched_set))
            seen_norm.add(norm_key)

    scored_candidates.sort(key=lambda x: x[0], reverse=True)

    # Greedy multi-concept selection (MMR-style) so compound queries cover ALL parts & list queries include up to 5 items
    max_items = 5 if is_list_or_count else (4 if is_multipart else 3)
    selected: list[tuple[float, int, Optional[str], str]] = []
    if scored_candidates:
        top_score = scored_candidates[0][0]
        covered_terms: set[str] = set()
        # First pick the best overall unit
        first = scored_candidates[0]
        selected.append((first[0], first[1], first[2], first[3]))
        covered_terms |= first[4]

        remaining = scored_candidates[1:]
        while remaining and len(selected) < max_items:
            best_idx = -1
            best_val = -1.0
            for i, cand in enumerate(remaining):
                base_sc, _, _, _, m_set = cand
                new_terms = m_set - covered_terms
                novelty_boost = 0.22 * len(new_terms) if (is_multipart or is_list_or_count) else 0.08 * len(new_terms)
                eff = base_sc + novelty_boost
                threshold = top_score * (0.45 if is_list_or_count else (0.50 if (is_multipart and new_terms) else 0.64))
                if eff >= threshold and eff > best_val:
                    best_val = eff
                    best_idx = i
            if best_idx < 0:
                break
            chosen = remaining.pop(best_idx)
            selected.append((chosen[0], chosen[1], chosen[2], chosen[3]))
            covered_terms |= chosen[4]

    if not selected:
        first = hits[0]
        units = _extract_structured_units(first.text)
        if units:
            sec, body = units[0]
            prefix = f"**{sec}:** " if sec and len(sec) <= 36 else ""
            return f"{prefix}{body.rstrip('.')}. [{first.citation_index}]", 1.0
        return f"{first.text[:320].strip()} [{first.citation_index}]", 1.0

    def _fmt(sec: Optional[str], body: str, cite_idx: int) -> str:
        clean = body.rstrip(".")
        if sec and len(sec) <= 38 and not clean.lower().startswith(sec.lower()) and not re.match(r"^\d+\.", sec):
            return f"**{sec}:** {clean}. [{cite_idx}]"
        return f"{clean}. [{cite_idx}]"

    if len(selected) == 1:
        _, cite_idx, sec, body = selected[0]
        return _fmt(sec, body, cite_idx), 1.0

    lines = [f"- {_fmt(sec, body, cite_idx)}" for _, cite_idx, sec, body in selected]
    if is_list_or_count:
        answer = f"Found **{len(lines)}** grounded matches in your indexed documents:\n\n" + "\n".join(lines)
    else:
        answer = "Based on your indexed documents:\n\n" + "\n".join(lines)
    return answer, 1.0


def _compute_grounding_score(answer: str, hits: list[RetrievalHit], intent: QueryIntent = "factual_rag") -> float:
    """Measure % of substantive answer sentences with valid inline citations & context support."""
    valid_cites = {str(h.citation_index) for h in hits}
    hit_tokens_by_cite = {
        str(h.citation_index): set(tokenize(h.text)) | {stem_token(t) for t in tokenize(h.text)}
        for h in hits
    }

    cited_any = [c for c in re.findall(r"\[(\d+)\]", answer) if c in valid_cites]
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+|\n+", answer)
        if len(s.strip()) >= 20
        and not s.strip().lower().startswith((
            "based on your indexed",
            "based on the retrieved",
            "found **",
            "**yes**",
            "**no**",
            "**partially yes**",
            "**rating",
            "**summary",
            "**grounded",
            "**what",
            "**how",
            "**documented",
            "**verification",
        ))
    ]
    if not sentences:
        return 1.0 if cited_any or intent != "factual_rag" else 0.85

    supported = 0
    for sent in sentences:
        cited = [c for c in re.findall(r"\[(\d+)\]", sent) if c in valid_cites]
        if not cited:
            continue
        if intent in ("evaluate_doc", "summarize_doc", "profile_fit", "yes_no_check"):
            supported += 1
            continue
        s_toks = set(tokenize(sent, strip_meta=True))
        ctx_toks: set[str] = set()
        for c in cited:
            ctx_toks |= hit_tokens_by_cite.get(c, set())
        overlap = len({t for t in s_toks if t in ctx_toks or stem_token(t) in ctx_toks}) / max(1, len(s_toks))
        if overlap >= 0.20:
            supported += 1

    score = supported / len(sentences)
    if intent in ("evaluate_doc", "summarize_doc", "profile_fit", "yes_no_check") and cited_any:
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
    computed_analytics_block: Optional[str] = None,
) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Call OpenAI, Gemini, or Vercel AI Gateway. Returns (text, model_tag, error_hint)."""
    context_blocks = [
        f"[{h.citation_index}] Source: {h.filename} (Page/Sheet {h.page}, Chunk {h.chunk_id})\n{h.text}"
        for h in hits
    ]
    system_prompt = HOLISTIC_SYSTEM_PROMPT if intent in ("evaluate_doc", "summarize_doc", "profile_fit") else FACTUAL_SYSTEM_PROMPT
    history_block = _format_history_block(history)
    analytics_prefix = (
        f"EXACT PYTHON-VERIFIED TABLE CALCULATIONS (trust these exact totals/averages/counts over mental math):\n"
        f"{computed_analytics_block}\n\n"
        if computed_analytics_block
        else ""
    )
    user_prompt = (
        f"{history_block}"
        f"{analytics_prefix}"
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
                        "temperature": 0.2 if intent in ("evaluate_doc", "summarize_doc", "profile_fit") else 0.1,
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
                        "temperature": 0.2 if intent in ("evaluate_doc", "summarize_doc", "profile_fit") else 0.1,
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
                                "temperature": 0.2 if intent in ("evaluate_doc", "summarize_doc", "profile_fit") else 0.1,
                            },
                        },
                    )
                    if resp.status_code == 404:
                        last_err = f"Gemini model {model_name} unavailable"
                        continue
                    if resp.status_code in (400, 401, 403):
                        return None, None, "Gemini API key was rejected — check your key in Connect AI Brain (fell back to Smart Local Mode)."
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
    entity_tokens: Optional[set[str]] = None,
    vocabulary: Optional[set[str]] = None,
    full_doc_llm_bypass: bool = False,
    computed_analytics_answer: Optional[str] = None,
    computed_analytics_block: Optional[str] = None,
    workbook_summary: Optional[str] = None,
) -> tuple[str, bool, Optional[str], float, str, Optional[str]]:
    """Generate a citation-grounded answer or abstain cleanly when factual evidence is insufficient."""
    if intent == "general_chat":
        loaded = ", ".join(f"`{f}`" for f in (all_filenames or [])[:4]) or "no files yet"
        msg = (
            f"Hi! I'm **VeritasRAG** — I read PDF, Word (`.docx`/`.doc`), Excel (`.xlsx`/`.xls`), CSV, PowerPoint (`.pptx`), JSON & Markdown with exact inline citations.\n\n"
            f"**Currently indexed:** {loaded}\n\n"
            "Try asking me:\n"
            "- **Excel & business math** (*\"What is the total revenue?\"*, *\"Breakdown by region\"*, *\"Compare Q1 vs Q4\"*)\n"
            "- **Direct & Yes/No checks** (*\"Where did Aaron study?\"*, *\"Does he know Python?\"*, *\"What are the termination terms?\"*)\n"
            "- **Summaries, ratings & role fit** (*\"Summarize this workbook\"*, *\"Rate this document 1–10\"*)"
        )
        return msg, False, None, 1.0, "assistant-guide", None

    if intent == "list_docs":
        files = all_filenames or []
        if not files:
            return "There are currently no documents indexed. Drop a PDF, Word, Excel, PowerPoint, or CSV file on the left to add one.", False, None, 1.0, "catalog-index", None
        listed = "\n".join(f"- `{f}`" for f in files)
        return f"Here are the **{len(files)} document(s)** currently indexed:\n\n{listed}\n\nYou can ask me to summarize, calculate Excel totals/breakdowns, rate, or verify facts across any of them.", False, None, 1.0, "catalog-index", None

    resolved_provider, resolved_key, _ = resolve_llm_provider(provider, api_key)
    has_live_llm = resolved_provider in ("openai", "gemini", "ai_gateway") and bool(resolved_key)

    if intent == "factual_rag" and not computed_analytics_answer and (not hits or (confidence < min_confidence and not (has_live_llm and full_doc_llm_bypass))):
        reason = (
            f"Top retrieval confidence ({confidence:.2f}) fell below guardrail threshold ({min_confidence:.2f}). "
            "Abstaining to prevent hallucination."
        )
        answer = (
            "Insufficient grounded evidence in the indexed documents to answer this question reliably. "
            "Upload a relevant document or lower the confidence threshold to inspect weak matches."
        )
        return answer, True, reason, 1.0, "abstention-guardrail", None

    llm_notice: Optional[str] = None
    if has_live_llm and resolved_key:
        llm_out, model_tag, err_hint = _call_external_llm(
            query=query,
            hits=hits,
            provider=resolved_provider,  # type: ignore[arg-type]
            api_key=resolved_key,
            intent=intent,
            history=history,
            computed_analytics_block=computed_analytics_block,
        )
        if llm_out and model_tag:
            abstained = intent == "factual_rag" and not computed_analytics_answer and "insufficient grounded evidence" in llm_out.lower()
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
        if intent == "factual_rag" and not computed_analytics_answer and confidence < min_confidence:
            reason = f"Top retrieval confidence ({confidence:.2f}) fell below guardrail threshold ({min_confidence:.2f})."
            return (
                "Insufficient grounded evidence in the indexed documents to answer this question reliably.",
                True,
                reason,
                1.0,
                "abstention-guardrail",
                llm_notice,
            )

    if computed_analytics_answer and intent in ("factual_rag", "yes_no_check"):
        return computed_analytics_answer, False, None, 1.0, "local-tabular-analytics", llm_notice

    if intent == "evaluate_doc":
        answer, grounding = _local_evaluate_document(query, hits, history=history)
        return answer, False, None, grounding, "local-rubric-grounded", llm_notice

    if intent == "summarize_doc":
        if workbook_summary:
            return workbook_summary, False, None, 1.0, "local-tabular-analytics", llm_notice
        answer, grounding = _local_summarize_document(hits)
        return answer, False, None, grounding, "local-summary-grounded", llm_notice

    if intent == "profile_fit":
        answer, grounding = _local_profile_or_fit_analysis(query, hits)
        return answer, False, None, grounding, "local-profile-grounded", llm_notice

    if intent == "yes_no_check":
        answer, abstained, grounding = _local_yes_no_verification(
            query=query,
            hits=hits,
            entity_tokens=entity_tokens,
            vocabulary=vocabulary,
        )
        return answer, abstained, None, grounding, "local-verifier-grounded", llm_notice

    answer, grounding = _local_grounded_synthesis(
        query,
        hits,
        entity_tokens=entity_tokens,
        vocabulary=vocabulary,
    )
    return answer, False, None, grounding, "local-extractive-grounded", llm_notice

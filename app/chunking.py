from __future__ import annotations

import hashlib
import io
import re
from typing import Sequence

from pypdf import PdfReader

from app.schemas import Chunk

# Matches standalone ALL-CAPS PDF section headings (e.g. EDUCATION, ENGINEERING EXPERIENCE, CORE TECHNICAL SKILLS)
_PDF_SECTION_HEADER_RE = re.compile(
    r"^(?:[A-Z][A-Z0-9 &/\-]{2,42})$"
)
# Common resume / report section headers that should always start a clean section boundary
_KNOWN_SECTION_PREFIXES = (
    "EDUCATION", "EXPERIENCE", "WORK EXPERIENCE", "ENGINEERING EXPERIENCE",
    "PROFESSIONAL EXPERIENCE", "SKILLS", "TECHNICAL SKILLS", "CORE TECHNICAL SKILLS",
    "PROJECTS", "SELECTED PROJECTS", "SELECTED ENGINEERING PROJECTS",
    "CERTIFICATIONS", "CERTIFICATES", "LICENSES", "AWARDS", "HONORS",
    "SUMMARY", "PROFESSIONAL SUMMARY", "PROFILE", "OBJECTIVE", "ABOUT",
    "PUBLICATIONS", "LANGUAGES", "VOLUNTEER", "REFERENCES", "INTERESTS",
    "LEADERSHIP", "ACHIEVEMENTS", "ACCOMPLISHMENTS",
)


def _is_section_header_line(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 52:
        return False
    upper = s.upper()
    if upper in _KNOWN_SECTION_PREFIXES:
        return True
    if _PDF_SECTION_HEADER_RE.match(s) and len(s.split()) <= 5 and not re.search(r"[@|]|https?://", s):
        # Avoid treating a person's name on line 1 as a split boundary unless it's a known section
        if any(kw in upper for kw in ("EXPERIENCE", "EDUCATION", "SKILL", "PROJECT", "CERTIF", "SUMMARY", "PROFILE", "AWARD", "WORK", "OBJECTIVE", "POLICY", "OVERVIEW", "ARCHITECTURE", "SECURITY", "PRICING")):
            return True
    return False


def normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    # Inject clean double-newline boundaries before standalone PDF section headings
    lines = text.splitlines()
    out_lines: list[str] = []
    for idx, raw_line in enumerate(lines):
        stripped = raw_line.strip()
        if idx > 0 and _is_section_header_line(stripped):
            if out_lines and out_lines[-1] != "":
                out_lines.append("")
            out_lines.append(stripped)
        else:
            out_lines.append(stripped)
    text = "\n".join(out_lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pages_from_pdf(raw_bytes: bytes) -> list[tuple[int, str]]:
    reader = PdfReader(io.BytesIO(raw_bytes))
    pages: list[tuple[int, str]] = []
    for idx, page in enumerate(reader.pages, start=1):
        extracted = normalize_whitespace(page.extract_text() or "")
        if extracted:
            pages.append((idx, extracted))
    return pages


def extract_pages_from_text(text: str) -> list[tuple[int, str]]:
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return []
    parts = [p.strip() for p in re.split(r"\n-{3,}page-{3,}\n", cleaned) if p.strip()]
    return [(i, part) for i, part in enumerate(parts, start=1)]


def _split_recursive(text: str, chunk_size: int, separators: Sequence[str]) -> list[str]:
    if len(text) <= chunk_size or not separators:
        return [text] if text.strip() else []

    sep = separators[0]
    parts = text.split(sep)
    if len(parts) == 1:
        return _split_recursive(text, chunk_size, separators[1:])

    merged: list[str] = []
    current = ""
    for part in parts:
        piece = part.strip()
        if not piece:
            continue
        # Keep distinct major sections (\n\n starting with a known section header) cleanly separated when current already has content
        starts_new_section = sep == "\n\n" and _is_section_header_line(piece.splitlines()[0])
        candidate = f"{current}{sep}{piece}" if current else piece
        if len(candidate) <= chunk_size and not (starts_new_section and len(current) >= 140):
            current = candidate
        else:
            if current:
                merged.append(current)
            if len(piece) > chunk_size:
                merged.extend(_split_recursive(piece, chunk_size, separators[1:]))
                current = ""
            else:
                current = piece
    if current:
        merged.append(current)
    return merged


def chunk_pages(
    doc_id: str,
    filename: str,
    pages: list[tuple[int, str]],
    chunk_size: int = 520,
    chunk_overlap: int = 90,
) -> list[Chunk]:
    """Structure-aware recursive chunker preserving headings, PDF sections, paragraphs & overlap."""
    overlap = min(chunk_overlap, max(0, chunk_size // 2))
    separators = ["\n## ", "\n### ", "\n\n", "\n", ". ", " "]
    chunks: list[Chunk] = []
    global_idx = 0

    for page_num, page_text in pages:
        raw_segments = _split_recursive(page_text, chunk_size, separators)
        cursor = 0
        prev_tail = ""

        for seg in raw_segments:
            seg_clean = seg.strip()
            if not seg_clean:
                continue

            first_line = seg_clean.splitlines()[0].strip()
            starts_clean_section = first_line.startswith("#") or _is_section_header_line(first_line)

            if prev_tail and overlap > 0 and not starts_clean_section:
                overlap_text = prev_tail[-overlap:].lstrip()
                space_idx = overlap_text.find(" ")
                if space_idx > 0 and len(overlap_text) > 30:
                    overlap_text = overlap_text[space_idx + 1 :]
                combined = f"{overlap_text}\n{seg_clean}" if overlap_text else seg_clean
            else:
                combined = seg_clean

            pos = page_text.find(seg_clean[:40], max(0, cursor - overlap))
            char_start = pos if pos >= 0 else cursor
            char_end = char_start + len(seg_clean)
            cursor = char_end

            chunk_hash = hashlib.sha1(f"{doc_id}:{page_num}:{global_idx}:{combined[:64]}".encode()).hexdigest()[:10]
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}-c{global_idx:03d}-{chunk_hash[:6]}",
                    doc_id=doc_id,
                    filename=filename,
                    page=page_num,
                    chunk_index=global_idx,
                    char_start=char_start,
                    char_end=char_end,
                    text=combined,
                    token_estimate=max(1, int(len(combined.split()) * 1.3)),
                )
            )
            prev_tail = seg_clean
            global_idx += 1

    return chunks

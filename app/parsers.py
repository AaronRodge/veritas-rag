from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any, Optional
from xml.etree import ElementTree as ET

from app.chunking import extract_pages_from_pdf, extract_pages_from_text, normalize_whitespace
from app.schemas import ParsedTable
from app.tabular_engine import build_table_rag_text, detect_header_and_build_table, parse_numeric_value


@dataclass
class ParsedDocument:
    filename: str
    file_format: str
    pages: list[tuple[int, str]]
    tables: list[ParsedTable] = field(default_factory=list)


def _col_letters_to_idx(col_str: str) -> int:
    idx = 0
    for ch in col_str.upper():
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def _expand_excel_range(ref_range: str, grid_vals: list[list[Any]]) -> list[float]:
    m = re.fullmatch(r"\$?([A-Za-z]+)\$?(\d+):\$?([A-Za-z]+)\$?(\d+)", ref_range.strip())
    if not m:
        return []
    c1, r1, c2, r2 = _col_letters_to_idx(m.group(1)), int(m.group(2)) - 1, _col_letters_to_idx(m.group(3)), int(m.group(4)) - 1
    out: list[float] = []
    for r in range(min(r1, r2), max(r1, r2) + 1):
        if 0 <= r < len(grid_vals):
            for c in range(min(c1, c2), max(c1, c2) + 1):
                if 0 <= c < len(grid_vals[r]):
                    num, _, _ = parse_numeric_value(grid_vals[r][c])
                    if num is not None:
                        out.append(num)
    return out


def _eval_simple_excel_formula(formula: str, grid_vals: list[list[Any]]) -> Optional[float]:
    """Evaluate common Excel formulas (=SUM, =AVERAGE, =MIN, =MAX, =COUNT, and basic cell arithmetic) when cached values are missing."""
    f = formula.strip()
    if not f.startswith("="):
        return None
    expr = f[1:].strip()

    func_m = re.fullmatch(r"(SUM|AVERAGE|AVG|MIN|MAX|COUNT)\(([^)]+)\)", expr, re.IGNORECASE)
    if func_m:
        fn = func_m.group(1).upper()
        args = [a.strip() for a in func_m.group(2).split(",")]
        nums: list[float] = []
        for arg in args:
            if ":" in arg:
                nums.extend(_expand_excel_range(arg, grid_vals))
            else:
                cell_m = re.fullmatch(r"\$?([A-Za-z]+)\$?(\d+)", arg)
                if cell_m:
                    c, r = _col_letters_to_idx(cell_m.group(1)), int(cell_m.group(2)) - 1
                    if 0 <= r < len(grid_vals) and 0 <= c < len(grid_vals[r]):
                        v, _, _ = parse_numeric_value(grid_vals[r][c])
                        if v is not None:
                            nums.append(v)
        if not nums:
            return None
        if fn == "SUM":
            return sum(nums)
        if fn in ("AVERAGE", "AVG"):
            return sum(nums) / len(nums)
        if fn == "MIN":
            return min(nums)
        if fn == "MAX":
            return max(nums)
        if fn == "COUNT":
            return float(len(nums))

    # Simple binary arithmetic between cells/numbers (e.g. =B2*C2, =C2-D2, =D2/B2, =B2+C2+D2)
    def repl_cell(m: re.Match[str]) -> str:
        c, r = _col_letters_to_idx(m.group(1)), int(m.group(2)) - 1
        if 0 <= r < len(grid_vals) and 0 <= c < len(grid_vals[r]):
            v, _, _ = parse_numeric_value(grid_vals[r][c])
            if v is not None:
                return str(v)
        return "0"

    substituted = re.sub(r"\$?([A-Za-z]+)\$?(\d+)", repl_cell, expr)
    if re.fullmatch(r"[0-9\.\+\-\*/\(\)\s]+", substituted):
        try:
            res = eval(substituted, {"__builtins__": {}}, {})  # noqa: S307 — strictly whitelisted arithmetic characters only
            if isinstance(res, (int, float)):
                return float(res)
        except Exception:
            return None
    return None


def _format_excel_cell(val: Any, number_format: str = "") -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return "Yes" if val else "No"
    if isinstance(val, (int, float)):
        nf = (number_format or "").lower()
        if "%" in nf:
            return f"{val * 100.0:.1f}%"
        if "$" in nf:
            return f"${val:,.2f}".rstrip("0").rstrip(".")
        if "€" in nf:
            return f"€{val:,.2f}".rstrip("0").rstrip(".")
        if "₱" in nf:
            return f"₱{val:,.2f}".rstrip("0").rstrip(".")
        if "£" in nf:
            return f"£{val:,.2f}".rstrip("0").rstrip(".")
        if isinstance(val, float) and val.is_integer():
            return str(int(val))
        return f"{val:.4f}".rstrip("0").rstrip(".") if isinstance(val, float) else str(val)
    return str(val).strip()


def parse_xlsx(filename: str, raw_bytes: bytes) -> ParsedDocument:
    import openpyxl

    wb_vals = openpyxl.load_workbook(io.BytesIO(raw_bytes), data_only=True)
    wb_forms = None

    pages: list[tuple[int, str]] = []
    tables: list[ParsedTable] = []

    for sheet_idx, sheet_name in enumerate(wb_vals.sheetnames, start=1):
        ws = wb_vals[sheet_name]
        max_r = min(ws.max_row or 0, 5000)
        max_c = min(ws.max_column or 0, 60)
        if max_r == 0 or max_c == 0:
            continue

        raw_grid: list[list[Any]] = []
        fmt_grid: list[list[str]] = []
        has_missing_cache = False

        for r in range(1, max_r + 1):
            row_vals: list[Any] = []
            row_fmts: list[str] = []
            for c in range(1, max_c + 1):
                cell = ws.cell(row=r, column=c)
                row_vals.append(cell.value)
                row_fmts.append(str(cell.number_format or ""))
            raw_grid.append(row_vals)
            fmt_grid.append(row_fmts)

        # Propagate merged cell top-left values cleanly across merged ranges
        for m_range in ws.merged_cells.ranges:
            if m_range.min_row <= max_r and m_range.min_col <= max_c:
                top_val = raw_grid[m_range.min_row - 1][m_range.min_col - 1]
                if top_val is not None:
                    for rr in range(m_range.min_row, min(m_range.max_row, max_r) + 1):
                        for cc in range(m_range.min_col, min(m_range.max_col, max_c) + 1):
                            if raw_grid[rr - 1][cc - 1] is None:
                                raw_grid[rr - 1][cc - 1] = top_val

        # Check if any cell is None where the formula sheet actually holds an un-cached formula
        if wb_forms is None:
            wb_forms = openpyxl.load_workbook(io.BytesIO(raw_bytes), data_only=False)
        ws_f = wb_forms[sheet_name]
        for r in range(1, max_r + 1):
            for c in range(1, max_c + 1):
                if raw_grid[r - 1][c - 1] is None:
                    f_val = ws_f.cell(row=r, column=c).value
                    if isinstance(f_val, str) and f_val.startswith("="):
                        has_missing_cache = True
                        break
            if has_missing_cache:
                break

        if has_missing_cache:
            # Two passes handle dependent formulas (e.g. row total -> grand total)
            for _ in range(2):
                for r in range(1, max_r + 1):
                    for c in range(1, max_c + 1):
                        if raw_grid[r - 1][c - 1] is None:
                            f_val = ws_f.cell(row=r, column=c).value
                            if isinstance(f_val, str) and f_val.startswith("="):
                                computed = _eval_simple_excel_formula(f_val, raw_grid)
                                if computed is not None:
                                    raw_grid[r - 1][c - 1] = computed

        str_grid = [
            [_format_excel_cell(raw_grid[r][c], fmt_grid[r][c]) for c in range(max_c)]
            for r in range(max_r)
        ]

        parsed_tbl = detect_header_and_build_table(sheet_name=sheet_name, page_num=sheet_idx, grid=str_grid)
        if parsed_tbl:
            tables.append(parsed_tbl)
            pages.append((sheet_idx, build_table_rag_text(parsed_tbl)))
        else:
            # Freeform / KPI sheet without a standard tabular layout — still extract cleanly
            non_empty_lines = [" | ".join(c for c in row if c) for row in str_grid if any(row)]
            if non_empty_lines:
                pages.append((sheet_idx, f"## Sheet: {sheet_name}\n" + "\n".join(non_empty_lines)))

    return ParsedDocument(filename=filename, file_format="xlsx", pages=pages, tables=tables)


def parse_xls(filename: str, raw_bytes: bytes) -> ParsedDocument:
    import xlrd

    wb = xlrd.open_workbook(file_contents=raw_bytes)
    pages: list[tuple[int, str]] = []
    tables: list[ParsedTable] = []

    for sheet_idx, sheet_name in enumerate(wb.sheet_names(), start=1):
        ws = wb.sheet_by_name(sheet_name)
        max_r = min(ws.nrows, 5000)
        max_c = min(ws.ncols, 60)
        if max_r == 0 or max_c == 0:
            continue
        str_grid = [
            [_format_excel_cell(ws.cell_value(r, c)) for c in range(max_c)]
            for r in range(max_r)
        ]
        parsed_tbl = detect_header_and_build_table(sheet_name=sheet_name, page_num=sheet_idx, grid=str_grid)
        if parsed_tbl:
            tables.append(parsed_tbl)
            pages.append((sheet_idx, build_table_rag_text(parsed_tbl)))
        else:
            non_empty_lines = [" | ".join(c for c in row if c) for row in str_grid if any(row)]
            if non_empty_lines:
                pages.append((sheet_idx, f"## Sheet: {sheet_name}\n" + "\n".join(non_empty_lines)))

    return ParsedDocument(filename=filename, file_format="xls", pages=pages, tables=tables)


def parse_csv_tsv(filename: str, raw_bytes: bytes) -> ParsedDocument:
    text = raw_bytes.decode("utf-8-sig", errors="replace")
    sample = text[:4096]
    delimiter = "\t" if filename.lower().endswith(".tsv") else ","
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        delimiter = dialect.delimiter
    except Exception:
        pass

    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    grid = [row for _, row in zip(range(5000), reader)]
    sheet_label = re.sub(r"\.(csv|tsv)$", "", filename, flags=re.IGNORECASE)
    parsed_tbl = detect_header_and_build_table(sheet_name=sheet_label, page_num=1, grid=grid)
    if parsed_tbl:
        return ParsedDocument(
            filename=filename,
            file_format="csv",
            pages=[(1, build_table_rag_text(parsed_tbl))],
            tables=[parsed_tbl],
        )
    return ParsedDocument(filename=filename, file_format="csv", pages=extract_pages_from_text(text), tables=[])


def parse_docx(filename: str, raw_bytes: bytes) -> ParsedDocument:
    import docx
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = docx.Document(io.BytesIO(raw_bytes))
    blocks: list[str] = []
    tables: list[ParsedTable] = []

    # Extract informative header text (deduplicated)
    seen_hdr: set[str] = set()
    for section in document.sections:
        hdr_txt = " | ".join(p.text.strip() for p in section.header.paragraphs if p.text.strip())
        if hdr_txt and hdr_txt not in seen_hdr:
            seen_hdr.add(hdr_txt)
            blocks.append(f"# {hdr_txt}")

    table_counter = 0
    for child in document.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, document)
            txt = para.text.strip()
            if not txt:
                continue
            style_name = (para.style.name or "").lower() if para.style else ""
            if "heading 1" in style_name or "title" in style_name:
                blocks.append(f"# {txt}")
            elif "heading 2" in style_name:
                blocks.append(f"## {txt}")
            elif "heading" in style_name:
                blocks.append(f"### {txt}")
            elif "list" in style_name:
                blocks.append(f"- {txt}")
            else:
                blocks.append(txt)
        elif isinstance(child, CT_Tbl):
            tbl = Table(child, document)
            grid: list[list[str]] = []
            for row in tbl.rows:
                # Deduplicate horizontally merged cells inside Word tables
                row_vals = [re.sub(r"\s+", " ", cell.text.strip()) for cell in row.cells]
                grid.append(row_vals)
            table_counter += 1
            tbl_name = f"Table {table_counter}"
            # If the preceding block was a short heading, name the table after it!
            if blocks and (blocks[-1].startswith("#") or len(blocks[-1]) <= 65):
                cand_name = re.sub(r"^#+\s*", "", blocks[-1]).strip()
                if cand_name:
                    tbl_name = cand_name[:50]
            parsed_tbl = detect_header_and_build_table(sheet_name=tbl_name, page_num=1, grid=grid)
            if parsed_tbl:
                tables.append(parsed_tbl)
                blocks.append(build_table_rag_text(parsed_tbl, max_prose_rows=120))
            else:
                flat_rows = [" | ".join(c for c in r if c) for r in grid if any(r)]
                if flat_rows:
                    blocks.append("\n".join(flat_rows))

    full_text = normalize_whitespace("\n\n".join(blocks))
    if not full_text:
        return ParsedDocument(filename=filename, file_format="docx", pages=[], tables=[])

    # Split long Word documents cleanly into logical ~3,200-char pages for clear page citations
    pages: list[tuple[int, str]] = []
    if len(full_text) <= 3800:
        pages = [(1, full_text)]
    else:
        cur = ""
        page_num = 1
        for block in full_text.split("\n\n"):
            if cur and len(cur) + len(block) > 3200:
                pages.append((page_num, cur.strip()))
                page_num += 1
                cur = block
            else:
                cur = f"{cur}\n\n{block}" if cur else block
        if cur.strip():
            pages.append((page_num, cur.strip()))

    return ParsedDocument(filename=filename, file_format="docx", pages=pages, tables=tables)


def _strip_rtf(text: str) -> str:
    text = re.sub(r"\\par[d]?", "\n", text)
    text = re.sub(r"\\tab", "\t", text)
    text = re.sub(r"\\'([0-9a-fA-F]{2})", lambda m: chr(int(m.group(1), 16)), text)
    text = re.sub(r"\{\\[^{}]*\}", "", text)
    text = re.sub(r"\\[a-zA-Z]+-?\d* ?", "", text)
    text = text.replace("{", "").replace("}", "")
    return normalize_whitespace(text)


def parse_legacy_doc_or_rtf(filename: str, raw_bytes: bytes) -> ParsedDocument:
    if raw_bytes.lstrip().startswith(b"{\\rtf"):
        cleaned = _strip_rtf(raw_bytes.decode("latin-1", errors="ignore"))
        return ParsedDocument(filename=filename, file_format="rtf", pages=extract_pages_from_text(cleaned))

    # If a .doc file is actually a misnamed .docx (ZIP archive)
    if raw_bytes[:2] == b"PK":
        try:
            return parse_docx(filename, raw_bytes)
        except Exception:
            pass

    # Pure-Python readable text recovery from legacy binary OLE .doc streams (UTF-16LE & ASCII runs)
    utf16_chunks = re.findall(rb"(?:[\x20-\x7e]\x00){10,}", raw_bytes)
    utf16_text = "\n".join(c.decode("utf-16le", errors="ignore").strip() for c in utf16_chunks)
    ascii_chunks = re.findall(rb"[\x20-\x7e\r\n\t]{16,}", raw_bytes)
    ascii_text = "\n".join(
        c.decode("latin-1", errors="ignore").strip()
        for c in ascii_chunks
        if not re.search(r"(Root Entry|WordDocument|Microsoft Office|Normal\.dotm|CompObj|SummaryInformation)", c.decode("latin-1", errors="ignore"))
    )
    chosen = utf16_text if len(utf16_text) >= len(ascii_text) else ascii_text
    cleaned = normalize_whitespace(chosen)
    return ParsedDocument(filename=filename, file_format="doc", pages=extract_pages_from_text(cleaned))


def parse_pptx(filename: str, raw_bytes: bytes) -> ParsedDocument:
    """Zero-dependency PowerPoint (.pptx) extractor preserving slide order, tables & speaker notes."""
    pages: list[tuple[int, str]] = []
    tables: list[ParsedTable] = []

    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        slide_files = sorted(
            [n for n in zf.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)],
            key=lambda s: int(re.search(r"(\d+)", s).group(1)),  # type: ignore[union-attr]
        )
        ns = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}

        for slide_idx, slide_path in enumerate(slide_files, start=1):
            root = ET.fromstring(zf.read(slide_path))
            slide_blocks: list[str] = [f"## Slide {slide_idx}"]

            # Extract embedded PowerPoint tables
            for tbl_el in root.findall(".//a:tbl", ns):
                grid: list[list[str]] = []
                for tr in tbl_el.findall("./a:tr", ns):
                    row = []
                    for tc in tr.findall("./a:tc", ns):
                        cell_txt = " ".join(t.text.strip() for t in tc.findall(".//a:t", ns) if t.text and t.text.strip())
                        row.append(cell_txt)
                    grid.append(row)
                ptbl = detect_header_and_build_table(sheet_name=f"Slide {slide_idx} Table", page_num=slide_idx, grid=grid)
                if ptbl:
                    tables.append(ptbl)
                    slide_blocks.append(build_table_rag_text(ptbl, max_prose_rows=80))

            # Extract slide text paragraphs
            for p_el in root.findall(".//a:p", ns):
                line = "".join(t.text for t in p_el.findall(".//a:t", ns) if t.text).strip()
                if line:
                    slide_blocks.append(line)

            # Extract optional speaker notes
            notes_path = f"ppt/notesSlides/notesSlide{slide_idx}.xml"
            if notes_path in zf.namelist():
                n_root = ET.fromstring(zf.read(notes_path))
                note_lines = [
                    "".join(t.text for t in p_el.findall(".//a:t", ns) if t.text).strip()
                    for p_el in n_root.findall(".//a:p", ns)
                ]
                note_lines = [n for n in note_lines if n and not n.isdigit()]
                if note_lines:
                    slide_blocks.append("Speaker Notes: " + " ".join(note_lines))

            slide_txt = normalize_whitespace("\n".join(slide_blocks))
            if slide_txt and slide_txt != f"## Slide {slide_idx}":
                pages.append((slide_idx, slide_txt))

    return ParsedDocument(filename=filename, file_format="pptx", pages=pages, tables=tables)


def parse_json_doc(filename: str, raw_bytes: bytes) -> ParsedDocument:
    text = raw_bytes.decode("utf-8-sig", errors="replace")
    try:
        obj = json.loads(text)
    except Exception:
        return ParsedDocument(filename=filename, file_format="json", pages=extract_pages_from_text(text))

    tables: list[ParsedTable] = []
    # If JSON is a list of flat/semi-flat dicts (or contains a primary list under a key), parse it as a rich analytics table!
    records: Optional[list[dict[str, Any]]] = None
    table_name = re.sub(r"\.json$", "", filename, flags=re.IGNORECASE)
    if isinstance(obj, list) and obj and all(isinstance(x, dict) for x in obj[:20]):
        records = obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, list) and len(v) >= 2 and all(isinstance(x, dict) for x in v[:20]):
                records = v
                table_name = k
                break

    if records:
        headers = list(dict.fromkeys(k for r in records[:200] for k in r.keys()))
        grid = [headers] + [
            [
                json.dumps(r.get(h)) if isinstance(r.get(h), (dict, list)) else str(r.get(h, "") if r.get(h) is not None else "")
                for h in headers
            ]
            for r in records[:3000]
        ]
        ptbl = detect_header_and_build_table(sheet_name=table_name, page_num=1, grid=grid)
        if ptbl:
            tables.append(ptbl)
            return ParsedDocument(filename=filename, file_format="json", pages=[(1, build_table_rag_text(ptbl))], tables=tables)

    # Otherwise flatten structured JSON into clean readable Markdown sections
    lines: list[str] = [f"# {filename}"]

    def _flatten(val: Any, prefix: str = "") -> None:
        if isinstance(val, dict):
            for k, v in val.items():
                key_path = f"{prefix}.{k}" if prefix else str(k)
                if isinstance(v, (dict, list)):
                    _flatten(v, key_path)
                else:
                    lines.append(f"- {key_path}: {v}")
        elif isinstance(val, list):
            for i, item in enumerate(val[:200], start=1):
                _flatten(item, f"{prefix}[{i}]")
        else:
            lines.append(f"- {prefix}: {val}")

    _flatten(obj)
    return ParsedDocument(filename=filename, file_format="json", pages=extract_pages_from_text("\n".join(lines)), tables=[])


class _CleanHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t in ("script", "style", "noscript"):
            self._skip += 1
        elif t in ("p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4"):
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("script", "style", "noscript") and self._skip > 0:
            self._skip -= 1
        elif t in ("td", "th"):
            self.parts.append(" | ")

    def handle_data(self, data: str) -> None:
        if self._skip == 0 and data.strip():
            self.parts.append(data.strip() + " ")


def parse_html_doc(filename: str, raw_bytes: bytes) -> ParsedDocument:
    parser = _CleanHTMLParser()
    parser.feed(raw_bytes.decode("utf-8", errors="replace"))
    cleaned = normalize_whitespace("".join(parser.parts))
    return ParsedDocument(filename=filename, file_format="html", pages=extract_pages_from_text(cleaned))


def parse_uploaded_file(filename: str, raw_bytes: bytes) -> ParsedDocument:
    """Unified multi-format business document & spreadsheet parser."""
    low = filename.lower()
    if low.endswith(".pdf"):
        return ParsedDocument(filename=filename, file_format="pdf", pages=extract_pages_from_pdf(raw_bytes))
    if low.endswith((".xlsx", ".xlsm")):
        return parse_xlsx(filename, raw_bytes)
    if low.endswith(".xls"):
        return parse_xls(filename, raw_bytes)
    if low.endswith((".csv", ".tsv")):
        return parse_csv_tsv(filename, raw_bytes)
    if low.endswith(".docx"):
        return parse_docx(filename, raw_bytes)
    if low.endswith((".doc", ".rtf")):
        return parse_legacy_doc_or_rtf(filename, raw_bytes)
    if low.endswith(".pptx"):
        return parse_pptx(filename, raw_bytes)
    if low.endswith(".json"):
        return parse_json_doc(filename, raw_bytes)
    if low.endswith((".html", ".htm")):
        return parse_html_doc(filename, raw_bytes)

    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw_bytes.decode("latin-1", errors="ignore")
    fmt = "md" if low.endswith(".md") else "txt"
    return ParsedDocument(filename=filename, file_format=fmt, pages=extract_pages_from_text(text))

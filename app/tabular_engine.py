from __future__ import annotations

import difflib
import math
import re
from collections import defaultdict
from statistics import mean, median
from typing import Optional

from app.schemas import ParsedTable

_SUMMARY_LABEL_RE = re.compile(
    r"^(grand\s+total|sub[\-\s]?total|total|net\s+total|overall|all\s+total|summary|average|avg|mean)\b",
    re.IGNORECASE,
)

_PERCENT_HEADER_RE = re.compile(
    r"(%|pct|percent|margin|rate|ratio|growth|share|yield|conversion|churn|retention|roi)",
    re.IGNORECASE,
)

_ID_HEADER_RE = re.compile(
    r"(^id$|_id$|\bid\b|code|zip|postal|phone|year|month|day|sku|invoice|order\s*#|ref)",
    re.IGNORECASE,
)

_PERIOD_PATTERNS = [
    re.compile(r"^q([1-4])(?:\s*['\-]?\d{2,4})?$", re.IGNORECASE),
    re.compile(r"^(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*(?:\s*['\-]?\d{2,4})?$", re.IGNORECASE),
    re.compile(r"^(20\d{2}|19\d{2}|fy\s*\d{2,4})$", re.IGNORECASE),
    re.compile(r"^(month|week|period)\s*\d+$", re.IGNORECASE),
]

_COL_SYNONYMS: dict[str, list[str]] = {
    "revenue": ["sales", "income", "turnover", "earnings", "gross", "arr", "mrr", "bookings", "make", "made", "earn", "earned", "sell", "sold"],
    "sales": ["revenue", "income", "turnover", "bookings", "amount", "sell", "sold", "make", "made"],
    "cost": ["expense", "expenses", "spend", "spending", "opex", "cogs", "budget", "payroll"],
    "expense": ["cost", "costs", "spend", "spending", "opex", "budget", "overhead"],
    "profit": ["net", "margin", "ebitda", "earnings", "income", "gain"],
    "margin": ["profit", "pct", "rate", "ratio"],
    "salary": ["pay", "compensation", "wage", "payroll", "stipend"],
    "quantity": ["qty", "units", "volume", "count", "headcount"],
    "price": ["rate", "cost", "fee", "amount", "value"],
    "region": ["territory", "area", "market", "country", "location", "geo"],
    "department": ["team", "division", "unit", "group", "org"],
    "rep": ["salesperson", "owner", "employee", "name", "agent", "manager", "lead"],
    "employee": ["staff", "person", "name", "member", "rep", "worker"],
    "product": ["item", "sku", "service", "plan", "category", "tier"],
    "status": ["state", "stage", "condition", "flag"],
}


def parse_numeric_value(raw: object) -> tuple[Optional[float], Optional[str], bool]:
    """
    Parse business numbers cleanly:
    - '$1,450,200.50' -> (1450200.5, '$', False)
    - '($15,200)' -> (-15200.0, '$', False)  (accounting negative)
    - '34.5%' -> (34.5, None, True)
    - '1.5M' -> (1500000.0, None, False)
    Returns (float_value_or_None, currency_symbol_or_None, is_explicit_percent).
    """
    if raw is None:
        return None, None, False
    if isinstance(raw, bool):
        return None, None, False
    if isinstance(raw, (int, float)):
        if math.isnan(raw) or math.isinf(raw):
            return None, None, False
        return float(raw), None, False

    s = str(raw).strip()
    if not s or s in ("-", "—", "–", "N/A", "n/a", "NA", "null", "None", "#N/A", "#DIV/0!", "#VALUE!", "#REF!"):
        return None, None, False

    negative = False
    if s.startswith("(") and s.endswith(")"):
        negative = True
        s = s[1:-1].strip()

    currency: Optional[str] = None
    for sym in ("$", "€", "£", "₱", "¥", "USD", "EUR", "PHP", "GBP"):
        if s.startswith(sym):
            currency = sym if len(sym) == 1 else ({"USD": "$", "EUR": "€", "PHP": "₱", "GBP": "£"}.get(sym, sym))
            s = s[len(sym):].strip()
            break
        if s.endswith(sym) and len(sym) > 1:
            currency = {"USD": "$", "EUR": "€", "PHP": "₱", "GBP": "£"}.get(sym, sym)
            s = s[:-len(sym)].strip()
            break

    is_pct = False
    if s.endswith("%"):
        is_pct = True
        s = s[:-1].strip()

    mult = 1.0
    if re.search(r"[0-9][kKmMbB]$", s):
        suffix = s[-1].upper()
        mult = {"K": 1e3, "M": 1e6, "B": 1e9}[suffix]
        s = s[:-1].strip()

    s_clean = s.replace(",", "").replace(" ", "")
    if not re.fullmatch(r"[+\-]?\d+(?:\.\d+)?", s_clean):
        return None, None, False

    val = float(s_clean) * mult
    if negative:
        val = -abs(val)
    return val, currency, is_pct


def format_business_number(
    val: float,
    currency: Optional[str] = None,
    is_percent: bool = False,
) -> str:
    if is_percent:
        # Handle decimal ratios stored as 0.345 -> 34.5% vs already-scaled 34.5 -> 34.5%
        display = val * 100.0 if (-1.5 <= val <= 1.5 and val != 0) else val
        return f"{display:,.1f}%"
    sign = "-" if val < 0 else ""
    av = abs(val)
    prefix = currency or ""
    if av == int(av) and av >= 10:
        return f"{sign}{prefix}{int(av):,}"
    if av >= 1000:
        return f"{sign}{prefix}{av:,.2f}".rstrip("0").rstrip(".")
    return f"{sign}{prefix}{av:,.2f}".rstrip("0").rstrip(".")


def _clean_header_names(raw_headers: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    cleaned: list[str] = []
    for idx, h in enumerate(raw_headers):
        name = re.sub(r"\s+", " ", str(h or "").strip())
        if not name:
            name = f"Column_{idx + 1}"
        base = name
        if base.lower() in seen:
            seen[base.lower()] += 1
            name = f"{base}_{seen[base.lower()]}"
        else:
            seen[base.lower()] = 1
        cleaned.append(name)
    return cleaned


def detect_header_and_build_table(
    sheet_name: str,
    page_num: int,
    grid: list[list[str]],
    max_stored_rows: int = 2000,
) -> Optional[ParsedTable]:
    """
    Given a raw 2D grid of cell strings from Excel, CSV, Word, or PPTX:
    - Skips blank spacer rows and title banners (preserving banners as notes)
    - Detects the true header row automatically
    - Separates summary/total rows from data rows so math never double-counts
    - Infers numeric, percent, currency, categorical, and primary label columns
    """
    non_empty_rows = [
        [str(cell or "").strip() for cell in row]
        for row in grid
        if any(str(cell or "").strip() for cell in row)
    ]
    if len(non_empty_rows) < 2:
        return None

    # Trim trailing empty columns across all rows
    max_cols = max(len(r) for r in non_empty_rows)
    padded = [r + [""] * (max_cols - len(r)) for r in non_empty_rows]
    used_col_indices = [c for c in range(max_cols) if any(r[c] for r in padded)]
    if len(used_col_indices) < 2:
        return None
    trimmed = [[r[c] for c in used_col_indices] for r in padded]

    # Detect header row within first 12 non-empty rows:
    # Prefer the first row with >= 2 text labels and majority non-numeric cells whose following rows contain data.
    header_idx = 0
    best_hdr_score = -1.0
    scan_limit = min(12, len(trimmed) - 1)
    for r_idx in range(scan_limit):
        row = trimmed[r_idx]
        non_empty = [c for c in row if c]
        if len(non_empty) < 2:
            continue
        text_cells = sum(1 for c in non_empty if parse_numeric_value(c)[0] is None and len(c) <= 60)
        num_cells = len(non_empty) - text_cells
        fill_ratio = len(non_empty) / len(row)
        # Check if the next row has similar or greater width and contains at least one number or distinct data
        next_non_empty = sum(1 for c in trimmed[r_idx + 1] if c)
        next_nums = sum(1 for c in trimmed[r_idx + 1] if parse_numeric_value(c)[0] is not None)
        score = (
            2.0 * (text_cells / max(1, len(non_empty)))
            + 1.2 * fill_ratio
            + (0.8 if next_non_empty >= 2 else 0.0)
            + (0.6 if next_nums >= 1 else 0.0)
            - (0.8 if num_cells > text_cells else 0.0)
            - (0.05 * r_idx)
        )
        if score > best_hdr_score:
            best_hdr_score = score
            header_idx = r_idx

    notes: list[str] = []
    for r_idx in range(header_idx):
        note_text = " — ".join(c for c in trimmed[r_idx] if c)
        if note_text:
            notes.append(note_text)

    headers = _clean_header_names(trimmed[header_idx])
    data_rows: list[dict[str, str]] = []
    summary_rows: list[dict[str, str]] = []

    for row in trimmed[header_idx + 1:]:
        non_empty = [c for c in row if c]
        if not non_empty:
            continue
        # Skip repeated header rows inside multi-page exports
        if [c.lower() for c in row[:len(headers)]] == [h.lower() for h in headers]:
            continue
        row_dict = {headers[i]: (row[i] if i < len(row) else "") for i in range(len(headers))}
        first_non_empty = next((row_dict[h] for h in headers if row_dict[h]), "")
        if _SUMMARY_LABEL_RE.match(first_non_empty):
            summary_rows.append(row_dict)
        else:
            data_rows.append(row_dict)

    if not data_rows:
        return None

    total_row_count = len(data_rows)
    # Infer column types across data rows
    numeric_cols: list[str] = []
    percent_cols: list[str] = []
    currency_map: dict[str, str] = {}
    categorical_cols: list[str] = []
    label_col: Optional[str] = None

    sample_rows = data_rows[:1500]
    for h in headers:
        vals = [r.get(h, "") for r in sample_rows if r.get(h, "")]
        if not vals:
            continue
        parsed = [parse_numeric_value(v) for v in vals]
        num_vals = [p[0] for p in parsed if p[0] is not None]
        pct_hits = sum(1 for p in parsed if p[2])
        currencies = [p[1] for p in parsed if p[1]]

        num_ratio = len(num_vals) / len(vals)
        is_id_like = bool(_ID_HEADER_RE.search(h)) and not currencies and pct_hits == 0

        if num_ratio >= 0.70 and not is_id_like:
            numeric_cols.append(h)
            if currencies:
                currency_map[h] = currencies[0]
            # Detect percent columns (explicit '%' or margin/rate header with ratios in [-1.5, 1.5])
            if pct_hits >= max(1, int(len(num_vals) * 0.5)) or (
                _PERCENT_HEADER_RE.search(h) and all(-1.5 <= v <= 1.5 for v in num_vals)
            ):
                percent_cols.append(h)
        else:
            unique_vals = {v.lower() for v in vals}
            if label_col is None and len(unique_vals) >= 2:
                label_col = h
            if 2 <= len(unique_vals) <= max(15, int(len(vals) * 0.65)):
                categorical_cols.append(h)

    if label_col is None:
        label_col = headers[0]

    return ParsedTable(
        sheet_name=sheet_name,
        page_num=page_num,
        headers=headers,
        rows=data_rows[:max_stored_rows],
        summary_rows=summary_rows[:20],
        numeric_columns=numeric_cols,
        percent_columns=percent_cols,
        currency_symbols=currency_map,
        categorical_columns=categorical_cols,
        label_column=label_col,
        notes=notes[:8],
        total_row_count=total_row_count,
    )


def _get_col_numbers(table: ParsedTable, col: str, rows: Optional[list[dict[str, str]]] = None) -> list[tuple[int, dict[str, str], float]]:
    source = rows if rows is not None else table.rows
    out: list[tuple[int, dict[str, str], float]] = []
    for idx, r in enumerate(source, start=1):
        val, _, _ = parse_numeric_value(r.get(col, ""))
        if val is not None:
            out.append((idx, r, val))
    return out


def _row_label(table: ParsedTable, row: dict[str, str], row_idx: int) -> str:
    parts: list[str] = []
    if table.label_column and row.get(table.label_column):
        parts.append(row[table.label_column])
    for cat in table.categorical_columns:
        if cat != table.label_column and row.get(cat) and len(parts) < 2:
            if row[cat] not in parts:
                parts.append(row[cat])
    return " / ".join(parts) if parts else f"Row {row_idx}"


def _pick_primary_metric(table: ParsedTable) -> Optional[str]:
    if not table.numeric_columns:
        return None
    # Prefer total/revenue/sales/profit/amount/cost/value columns over rate/percentage columns
    non_pct = [c for c in table.numeric_columns if c not in table.percent_columns]
    pool = non_pct or table.numeric_columns
    for kw in ("total", "revenue", "sales", "profit", "net", "amount", "cost", "expense", "budget", "salary", "value", "score"):
        for col in pool:
            if kw in col.lower():
                return col
    return pool[-1]


def build_sheet_digest_text(table: ParsedTable) -> str:
    """Create a rich, mathematically verified executive analytics digest for RAG indexing."""
    lines: list[str] = [f"## Sheet / Table: {table.sheet_name} (Executive Analytics Summary)"]
    if table.notes:
        lines.append("Notes: " + " | ".join(table.notes))
    lines.append(
        f"Schema: {table.total_row_count} data rows across {len(table.headers)} columns: {', '.join(table.headers)}."
    )

    # Numeric KPI summary (exact Totals, Averages, Min, Max with entity names)
    if table.numeric_columns:
        lines.append("\n### Computed Column Totals, Averages & Extremes")
        for col in table.numeric_columns[:10]:
            entries = _get_col_numbers(table, col)
            if not entries:
                continue
            vals = [e[2] for e in entries]
            cur = table.currency_symbols.get(col)
            is_pct = col in table.percent_columns
            max_e = max(entries, key=lambda e: e[2])
            min_e = min(entries, key=lambda e: e[2])
            max_lbl = _row_label(table, max_e[1], max_e[0])
            min_lbl = _row_label(table, min_e[1], min_e[0])
            avg_s = format_business_number(mean(vals), cur, is_pct)
            max_s = format_business_number(max_e[2], cur, is_pct)
            min_s = format_business_number(min_e[2], cur, is_pct)
            if is_pct:
                lines.append(f"- {col}: Average = {avg_s} | Highest = {max_s} ({max_lbl}) | Lowest = {min_s} ({min_lbl}).")
            else:
                sum_s = format_business_number(sum(vals), cur, False)
                lines.append(
                    f"- {col}: Total = {sum_s} | Average = {avg_s} | Highest = {max_s} ({max_lbl}) | Lowest = {min_s} ({min_lbl})."
                )

    # Top-3 & Bottom-3 by primary metric
    primary = _pick_primary_metric(table)
    if primary:
        entries = _get_col_numbers(table, primary)
        if len(entries) >= 3:
            cur = table.currency_symbols.get(primary)
            is_pct = primary in table.percent_columns
            ranked = sorted(entries, key=lambda e: e[2], reverse=True)
            top3 = ", ".join(f"{_row_label(table, e[1], e[0])} ({format_business_number(e[2], cur, is_pct)})" for e in ranked[:3])
            bot3 = ", ".join(f"{_row_label(table, e[1], e[0])} ({format_business_number(e[2], cur, is_pct)})" for e in ranked[-3:][::-1])
            lines.append(f"\nTop performers by {primary}: {top3}.")
            lines.append(f"Lowest performers by {primary}: {bot3}.")

    # Category Group-By Aggregations
    if primary and table.categorical_columns:
        cur = table.currency_symbols.get(primary)
        is_pct = primary in table.percent_columns
        for cat_col in table.categorical_columns[:2]:
            groups: dict[str, list[float]] = defaultdict(list)
            for _, row, val in _get_col_numbers(table, primary):
                key = row.get(cat_col, "").strip() or "(Blank)"
                groups[key].append(val)
            if 2 <= len(groups) <= 12:
                agg_parts = []
                sorted_g = sorted(groups.items(), key=lambda kv: mean(kv[1]) if is_pct else sum(kv[1]), reverse=True)
                for g_name, g_vals in sorted_g[:8]:
                    metric_str = (
                        f"avg {format_business_number(mean(g_vals), cur, True)}"
                        if is_pct
                        else f"total {format_business_number(sum(g_vals), cur, False)}"
                    )
                    agg_parts.append(f"{g_name}: {metric_str} ({len(g_vals)} rows)")
                lines.append(f"Breakdown of {primary} by {cat_col}: " + "; ".join(agg_parts) + ".")

    # Time-period trend detection (e.g. Q1 -> Q4 or Jan -> Dec or 2024 -> 2026)
    period_cols = [
        c for c in table.numeric_columns
        if any(p.match(c.strip()) for p in _PERIOD_PATTERNS)
    ]
    if len(period_cols) >= 2:
        first_c, last_c = period_cols[0], period_cols[-1]
        first_sum = sum(e[2] for e in _get_col_numbers(table, first_c))
        last_sum = sum(e[2] for e in _get_col_numbers(table, last_c))
        cur = table.currency_symbols.get(first_c) or table.currency_symbols.get(last_c)
        if first_sum != 0:
            pct_chg = ((last_sum - first_sum) / abs(first_sum)) * 100.0
            sign = "+" if pct_chg >= 0 else ""
            lines.append(
                f"Period Trend ({first_c} to {last_c}): {format_business_number(first_sum, cur)} -> "
                f"{format_business_number(last_sum, cur)} ({sign}{pct_chg:.1f}%)."
            )

    if table.summary_rows:
        for sr in table.summary_rows[:2]:
            kv = " | ".join(f"{k}={v}" for k, v in sr.items() if v)
            if kv:
                lines.append(f"Reported Summary Row in Sheet: {kv}.")

    return "\n".join(lines)


def build_table_rag_text(table: ParsedTable, max_prose_rows: int = 250) -> str:
    """Render both the executive analytics digest AND header-preserving key-value rows for RAG chunking."""
    digest = build_sheet_digest_text(table)
    row_lines: list[str] = [f"\n### Detailed Records — {table.sheet_name} (Columns: {', '.join(table.headers)})"]
    for idx, row in enumerate(table.rows[:max_prose_rows], start=1):
        kv = " | ".join(f"{k}: {v}" for k, v in row.items() if v)
        if kv:
            row_lines.append(f"- Row {idx} ({table.sheet_name}): {kv}.")
    if table.total_row_count > max_prose_rows:
        row_lines.append(
            f"- Note: Showing first {max_prose_rows} of {table.total_row_count} detailed rows in text index; "
            f"all computed totals, averages, rankings, and filters cover all {min(table.total_row_count, len(table.rows))} parsed rows."
        )
    return digest + "\n" + "\n".join(row_lines)


def _match_column(query_lower: str, columns: list[str]) -> list[tuple[float, str]]:
    """Score table columns against a user query using exact match, token overlap, synonyms, and fuzzy matching."""
    q_tokens = set(re.findall(r"[a-z0-9_]+", query_lower))
    scored: list[tuple[float, str]] = []
    for col in columns:
        c_low = col.lower().strip()
        c_tokens = set(re.findall(r"[a-z0-9_]+", c_low))
        sc = 0.0
        if c_low and re.search(rf"\b{re.escape(c_low)}\b", query_lower):
            sc += 3.0
        direct = q_tokens & c_tokens
        if direct:
            sc += 1.6 * (len(direct) / max(1, len(c_tokens))) + 0.4 * len(direct)
        # Business column synonyms
        for key, syns in _COL_SYNONYMS.items():
            if (key in c_tokens or any(s in c_tokens for s in syns)) and (key in q_tokens or any(s in q_tokens for s in syns)):
                sc += 1.1
        # Fuzzy typo rescue on column names (e.g. "revnue" -> "revenue", "margn" -> "margin")
        if sc == 0.0:
            for qt in q_tokens:
                if len(qt) >= 5:
                    for ct in c_tokens:
                        if len(ct) >= 4 and difflib.SequenceMatcher(None, qt, ct).ratio() >= 0.80:
                            sc += 1.2
        if sc > 0:
            scored.append((sc, col))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored


def _metric_label(prefix: str, col: str) -> str:
    if col.lower().startswith(prefix.lower() + " ") or col.lower() == prefix.lower():
        return col
    return f"{prefix} {col}"


def build_workbook_executive_summary(tables_with_doc: list[tuple[str, str, ParsedTable]]) -> str:
    """Build a crisp executive summary covering every sheet, key totals, leaders, and growth trends."""
    if not tables_with_doc:
        return ""
    _, fname, _ = tables_with_doc[0]
    lines: list[str] = [f"**Executive Workbook Analysis: `{fname}`** ({len(tables_with_doc)} sheet/table{'s' if len(tables_with_doc) != 1 else ''})\n"]
    for idx, (_, _, tbl) in enumerate(tables_with_doc, start=1):
        cite = f"[{min(idx, len(tables_with_doc))}]"
        lines.append(f"**{idx}. Sheet `{tbl.sheet_name}`** ({tbl.total_row_count} rows · {len(tbl.headers)} columns) {cite}")
        primary = _pick_primary_metric(tbl)
        if primary:
            entries = _get_col_numbers(tbl, primary)
            if entries:
                vals = [e[2] for e in entries]
                cur = tbl.currency_symbols.get(primary)
                is_pct = primary in tbl.percent_columns
                top_e = max(entries, key=lambda e: e[2])
                low_e = min(entries, key=lambda e: e[2])
                if is_pct:
                    lines.append(f"- **{_metric_label('Average', primary)}:** {format_business_number(mean(vals), cur, True)} (Range: {format_business_number(low_e[2], cur, True)} to {format_business_number(top_e[2], cur, True)}) {cite}")
                else:
                    lines.append(f"- **{_metric_label('Total', primary)}:** {format_business_number(sum(vals), cur, False)} (Avg: {format_business_number(mean(vals), cur, False)}) {cite}")
                    lines.append(f"- **Leader:** {_row_label(tbl, top_e[1], top_e[0])} ({format_business_number(top_e[2], cur, False)}) · **Lowest:** {_row_label(tbl, low_e[1], low_e[0])} ({format_business_number(low_e[2], cur, False)}) {cite}")
        # Check secondary percent metric (e.g. Profit Margin)
        for pct_col in tbl.percent_columns[:1]:
            if pct_col != primary:
                p_vals = [e[2] for e in _get_col_numbers(tbl, pct_col)]
                if p_vals:
                    lines.append(f"- **{_metric_label('Average', pct_col)}:** {format_business_number(mean(p_vals), None, True)} {cite}")
        # Check period trend
        period_cols = [c for c in tbl.numeric_columns if any(p.match(c.strip()) for p in _PERIOD_PATTERNS)]
        if len(period_cols) >= 2:
            c1, c2 = period_cols[0], period_cols[-1]
            s1 = sum(e[2] for e in _get_col_numbers(tbl, c1))
            s2 = sum(e[2] for e in _get_col_numbers(tbl, c2))
            cur = tbl.currency_symbols.get(c1) or tbl.currency_symbols.get(c2)
            if s1 != 0:
                chg = (s2 - s1) / abs(s1) * 100.0
                sign = "+" if chg >= 0 else ""
                lines.append(f"- **Growth ({c1} → {c2}):** {format_business_number(s1, cur)} → {format_business_number(s2, cur)} ({sign}{chg:.1f}%) {cite}")
        lines.append("")
    return "\n".join(lines).strip()


def _detect_row_filters(query_lower: str, table: ParsedTable) -> tuple[list[dict[str, str]], list[str], dict[str, list[str]]]:
    """Detect value filters mentioned in the query (supporting multiple values in the same column like 'North America vs APAC')."""
    matched_filters: list[tuple[str, str]] = []
    candidate_cols = list(dict.fromkeys(([table.label_column] if table.label_column else []) + table.categorical_columns + [c for c in table.headers if c not in table.numeric_columns]))

    for col in candidate_cols:
        unique_vals = list(dict.fromkeys(r.get(col, "").strip() for r in table.rows if r.get(col, "").strip()))
        unique_vals.sort(key=len, reverse=True)
        matched_spans: list[str] = []
        for val in unique_vals:
            v_low = val.lower()
            if len(v_low) < 2:
                continue
            if any(v_low in prev for prev in matched_spans):
                continue
            if re.search(rf"\b{re.escape(v_low)}\b", query_lower):
                matched_filters.append((col, val))
                matched_spans.append(v_low)

    if not matched_filters:
        return table.rows, [], {}

    by_col_vals: dict[str, list[str]] = defaultdict(list)
    by_col_low: dict[str, set[str]] = defaultdict(set)
    for col, val in matched_filters:
        if val.lower() not in by_col_low[col]:
            by_col_low[col].add(val.lower())
            by_col_vals[col].append(val)

    filtered = [
        r for r in table.rows
        if all(r.get(col, "").strip().lower() in allowed for col, allowed in by_col_low.items())
    ]
    filter_desc = [f"{col} = {', '.join(vals)}" for col, vals in by_col_vals.items()]
    return (filtered if filtered else table.rows), (filter_desc if filtered else []), (dict(by_col_vals) if filtered else {})


def answer_tabular_question(
    query: str,
    tables_with_doc: list[tuple[str, str, ParsedTable]],
) -> Optional[tuple[str, str, str, int, str]]:
    """
    Execute exact deterministic Python analytics over Excel / CSV / Word / PPTX tables.
    tables_with_doc: list of (doc_id, filename, ParsedTable)
    Returns Optional[(local_markdown_answer, llm_verified_facts_block, doc_id, page_num, sheet_name)].
    """
    if not tables_with_doc:
        return None

    q_lower = query.strip().lower()

    # Workbook sheet count / list question
    if re.search(r"\b(how\s+many\s+sheets?|what\s+sheets?|list\s+(?:all\s+)?sheets?|tabs?\s+in)\b", q_lower):
        doc_id, fname, first_tbl = tables_with_doc[0]
        sheet_lines = [
            f"- **{t.sheet_name}** — {t.total_row_count} rows, {len(t.headers)} columns ({', '.join(t.headers[:6])})"
            for _, _, t in tables_with_doc
        ]
        ans = f"**`{fname}` contains {len(tables_with_doc)} sheet(s) / table(s):** [1]\n\n" + "\n".join(sheet_lines)
        return ans, ans, doc_id, first_tbl.page_num, first_tbl.sheet_name

    # Detect analytical / quantitative / lookup intent
    is_sum = bool(re.search(r"\b(total|sum|combined|overall|altogether|aggregate)\b", q_lower))
    is_avg = bool(re.search(r"\b(average|avg|mean|median)\b", q_lower))
    is_max = bool(re.search(r"\b(highest|top\s*\d*|best|largest|biggest|maximum|max|most|leader|leading|who\s+(?:made|earned|sold|has)\s+the\s+most)\b", q_lower))
    is_min = bool(re.search(r"\b(lowest|worst|smallest|least|minimum|min|bottom\s*\d*)\b", q_lower))
    is_count = bool(re.search(r"\b(how\s+many|count\s+of|number\s+of\s+(?:rows|records|deals|employees|items|orders|invoices|customers|products|entries))\b", q_lower))
    is_groupby = bool(re.search(r"\b(breakdown|group\s*by|grouped\s+by|per\s+[a-z]+|by\s+[a-z]+|each\s+[a-z]+)\b", q_lower))
    is_compare = bool(re.search(r"\b(compare|comparison|versus|\bvs\.?\b|growth|trend|change\s+from|difference\s+between|higher\s+than|greater\s+than|more\s+than|lower\s+than|less\s+than|bigger\s+than|better\s+than)\b", q_lower))
    is_filter_list = bool(re.search(r"\b(show\s+all|list\s+all|which\s+(?:rows|deals|invoices|employees|items|orders|regions|products|departments)|where\s+[a-z]+\s+is)\b", q_lower))

    # Score which table best fits the user query
    best_entry = None
    best_tbl_score = -1.0
    for doc_id, fname, tbl in tables_with_doc:
        sc = 0.0
        if tbl.sheet_name.lower() in q_lower:
            sc += 5.0
        col_matches = _match_column(q_lower, tbl.headers)
        if col_matches:
            sc += col_matches[0][0] * 1.5
        _, filter_desc_tmp, _ = _detect_row_filters(q_lower, tbl)
        if filter_desc_tmp:
            sc += 2.2 * len(filter_desc_tmp)
        if (is_sum or is_avg or is_max or is_min or is_compare) and tbl.numeric_columns:
            sc += 0.5
        if (is_max or is_min or is_sum or is_avg) and re.search(r"\b(deal|deals|row|rows|record|records|entry|item|sale|sales|order|orders|invoice|invoices|performer|account|one)\b", q_lower) and tbl.numeric_columns:
            sc += 0.8
        if sc > best_tbl_score:
            best_tbl_score = sc
            best_entry = (doc_id, fname, tbl)

    if best_entry is None:
        return None
    doc_id, fname, table = best_entry

    rows_filtered, filter_desc, by_col_vals = _detect_row_filters(q_lower, table)
    filter_note = f" (filtered by {', '.join(filter_desc)})" if filter_desc else ""
    num_col_matches = _match_column(q_lower, table.numeric_columns)
    cat_col_matches = _match_column(q_lower, table.categorical_columns)
    all_col_matches = _match_column(q_lower, table.headers)

    has_tabular_signal = (
        is_sum or is_avg or is_max or is_min or is_count or is_groupby or is_compare or is_filter_list
        or bool(filter_desc)
    )
    if not has_tabular_signal:
        return None

    if best_tbl_score < 1.0 and not is_count:
        return None

    target_metric = num_col_matches[0][1] if num_col_matches else _pick_primary_metric(table)
    sheet_ref = f"`{fname}` — Sheet **{table.sheet_name}**"

    # 0. Compare two entities/groups in the same column (e.g. "Is North America higher than APAC?", "Compare APAC vs EMEA")
    multi_val_col = next((c for c, vals in by_col_vals.items() if len(vals) >= 2), None)
    if multi_val_col and is_compare and target_metric:
        # Preserve mention order from the user's question (so "Is A higher than B?" checks A vs B!)
        mentioned = sorted(by_col_vals[multi_val_col], key=lambda v: q_lower.find(v.lower()))
        v_a, v_b = mentioned[0], mentioned[1]
        rows_a = [r for r in table.rows if r.get(multi_val_col, "").strip().lower() == v_a.lower()]
        rows_b = [r for r in table.rows if r.get(multi_val_col, "").strip().lower() == v_b.lower()]
        nums_a = [e[2] for e in _get_col_numbers(table, target_metric, rows_a)]
        nums_b = [e[2] for e in _get_col_numbers(table, target_metric, rows_b)]
        if nums_a and nums_b:
            cur = table.currency_symbols.get(target_metric)
            is_pct = target_metric in table.percent_columns
            val_a = mean(nums_a) if is_pct else sum(nums_a)
            val_b = mean(nums_b) if is_pct else sum(nums_b)
            diff = val_a - val_b
            pct_diff = (abs(diff) / abs(val_b) * 100.0) if val_b != 0 else 0.0
            agg_lbl = "Average" if is_pct else "Total"

            asks_lower = bool(re.search(r"\b(lower|less|smaller)\s+than\b", q_lower))
            asks_higher = bool(re.search(r"\b(higher|greater|more|bigger|better)\s+than\b", q_lower))
            is_yn = bool(re.match(r"^(is|are|does|did)\b", q_lower)) and (asks_higher or asks_lower)

            verdict_prefix = ""
            if is_yn:
                truth = (val_a < val_b) if asks_lower else (val_a > val_b)
                verdict_prefix = f"**{'Yes' if truth else 'No'}** — "

            winner, loser = (v_a, v_b) if val_a >= val_b else (v_b, v_a)
            ans = (
                f"{verdict_prefix}**{winner}** leads **{loser}** in **{_metric_label(agg_lbl, target_metric)}** by "
                f"**{format_business_number(abs(diff), cur, is_pct)}** ({pct_diff:.1f}%) ({sheet_ref}) [1]\n\n"
                f"- **{v_a}:** {format_business_number(val_a, cur, is_pct)} ({len(nums_a)} rows) [1]\n"
                f"- **{v_b}:** {format_business_number(val_b, cur, is_pct)} ({len(nums_b)} rows) [1]"
            )
            return ans, ans, doc_id, table.page_num, table.sheet_name

    # 1. Compare two columns (e.g. "Compare Q1 and Q4", "growth from Q1 to Q4")
    if is_compare and len(num_col_matches) >= 2:
        c1, c2 = num_col_matches[0][1], num_col_matches[1][1]
        # Preserve sheet column order (e.g. Q1 before Q4)
        if table.headers.index(c1) > table.headers.index(c2):
            c1, c2 = c2, c1
        v1 = [e[2] for e in _get_col_numbers(table, c1, rows_filtered)]
        v2 = [e[2] for e in _get_col_numbers(table, c2, rows_filtered)]
        if v1 and v2:
            cur = table.currency_symbols.get(c1) or table.currency_symbols.get(c2)
            is_pct = (c1 in table.percent_columns) or (c2 in table.percent_columns)
            agg1 = mean(v1) if is_pct else sum(v1)
            agg2 = mean(v2) if is_pct else sum(v2)
            diff = agg2 - agg1
            pct_chg = (diff / abs(agg1) * 100.0) if agg1 != 0 else 0.0
            sign = "+" if diff >= 0 else ""
            lbl = "Average" if is_pct else "Total"
            ans = (
                f"**{c1} vs {c2} Comparison** ({sheet_ref}{filter_note}) [1]\n\n"
                f"- **{c1} ({lbl}):** {format_business_number(agg1, cur, is_pct)} [1]\n"
                f"- **{c2} ({lbl}):** {format_business_number(agg2, cur, is_pct)} [1]\n"
                f"- **Change:** {sign}{format_business_number(diff, cur, is_pct)} ({sign}{pct_chg:.1f}%) across {len(rows_filtered)} rows [1]"
            )
            return ans, ans, doc_id, table.page_num, table.sheet_name

    # 2. Group-By Breakdown ("revenue by region", "expenses per department")
    if is_groupby and target_metric and table.categorical_columns:
        group_col = None
        if cat_col_matches:
            group_col = cat_col_matches[0][1]
        else:
            # Check explicit "by <word>" / "per <word>"
            m = re.search(r"\b(?:by|per|each)\s+([a-z0-9_]+)", q_lower)
            if m:
                gm = _match_column(m.group(1), table.categorical_columns)
                if gm:
                    group_col = gm[0][1]
        if group_col is None:
            group_col = table.categorical_columns[0]

        cur = table.currency_symbols.get(target_metric)
        is_pct = target_metric in table.percent_columns
        groups: dict[str, list[float]] = defaultdict(list)
        for _, row, val in _get_col_numbers(table, target_metric, rows_filtered):
            g_key = row.get(group_col, "").strip() or "(Blank)"
            groups[g_key].append(val)
        if groups:
            sorted_groups = sorted(groups.items(), key=lambda kv: mean(kv[1]) if is_pct else sum(kv[1]), reverse=True)
            grand = sum(sum(v) for v in groups.values())
            lines = []
            for g_name, g_vals in sorted_groups[:12]:
                if is_pct:
                    lines.append(f"- **{g_name}:** Avg {format_business_number(mean(g_vals), cur, True)} ({len(g_vals)} rows) [1]")
                else:
                    s_val = sum(g_vals)
                    share = (s_val / grand * 100.0) if grand > 0 else 0.0
                    lines.append(
                        f"- **{g_name}:** {format_business_number(s_val, cur, False)} ({share:.1f}% share · {len(g_vals)} rows · avg {format_business_number(mean(g_vals), cur, False)}) [1]"
                    )
            ans = f"**{target_metric} Breakdown by {group_col}** ({sheet_ref}{filter_note}):\n\n" + "\n".join(lines)
            return ans, ans, doc_id, table.page_num, table.sheet_name

    # 3. Highest / Top-N or Lowest / Bottom-N
    if (is_max or is_min) and target_metric:
        entries = _get_col_numbers(table, target_metric, rows_filtered)
        if entries:
            cur = table.currency_symbols.get(target_metric)
            is_pct = target_metric in table.percent_columns
            # Check if user asked for top category ("which region has the highest sales?") that aggregates multiple rows
            cat_in_query = cat_col_matches[0][1] if cat_col_matches else None
            if cat_in_query and not filter_desc:
                groups = defaultdict(list)
                for _, row, val in entries:
                    groups[row.get(cat_in_query, "(Blank)")].append(val)
                if len(groups) >= 2 and any(len(v) > 1 for v in groups.values()):
                    ranked_g = sorted(groups.items(), key=lambda kv: mean(kv[1]) if is_pct else sum(kv[1]), reverse=is_max)
                    top_n_m = re.search(r"\b(?:top|bottom)\s*(\d+)\b", q_lower)
                    k = min(len(ranked_g), int(top_n_m.group(1))) if top_n_m else min(3, len(ranked_g))
                    label_word = "Highest" if is_max else "Lowest"
                    lines = []
                    for idx, (g_name, g_vals) in enumerate(ranked_g[:k], start=1):
                        val_fmt = format_business_number(mean(g_vals) if is_pct else sum(g_vals), cur, is_pct)
                        lines.append(f"{idx}. **{g_name}** — {val_fmt} ({len(g_vals)} rows) [1]")
                    ans = f"**{label_word} {cat_in_query} by {target_metric}** ({sheet_ref}):\n\n" + "\n".join(lines)
                    return ans, ans, doc_id, table.page_num, table.sheet_name

            ranked = sorted(entries, key=lambda e: e[2], reverse=is_max)
            top_n_m = re.search(r"\b(?:top|bottom)\s*(\d+)\b", q_lower)
            k = min(len(ranked), int(top_n_m.group(1))) if top_n_m else (3 if "top" in q_lower or "bottom" in q_lower else 1)
            label_word = "Highest" if is_max else "Lowest"
            if k == 1:
                r_idx, row, val = ranked[0]
                lbl = _row_label(table, row, r_idx)
                val_fmt = format_business_number(val, cur, is_pct)
                detail = " | ".join(f"{c}: {v}" for c, v in row.items() if v)
                ans = (
                    f"**{label_word} {target_metric}:** **{lbl}** with **{val_fmt}** ({sheet_ref}{filter_note}) [1]\n\n"
                    f"- Row {r_idx}: {detail} [1]"
                )
                return ans, ans, doc_id, table.page_num, table.sheet_name
            lines = [
                f"{pos}. **{_row_label(table, row, r_idx)}** — {format_business_number(val, cur, is_pct)} (Row {r_idx}) [1]"
                for pos, (r_idx, row, val) in enumerate(ranked[:k], start=1)
            ]
            ans = f"**{label_word} {k} by {target_metric}** ({sheet_ref}{filter_note}):\n\n" + "\n".join(lines)
            return ans, ans, doc_id, table.page_num, table.sheet_name

    # 4. Exact Total / Sum / Average / Median (or direct numeric metric lookup on filtered rows e.g. "Maria Santos's revenue" / "profit margin in APAC")
    if (is_sum or is_avg or (bool(filter_desc) and bool(num_col_matches) and not is_count and not is_filter_list)) and target_metric:
        entries = _get_col_numbers(table, target_metric, rows_filtered)
        if entries:
            vals = [e[2] for e in entries]
            cur = table.currency_symbols.get(target_metric)
            is_pct = target_metric in table.percent_columns

            # Single exact record cell lookup (e.g. "What is Maria Santos's revenue?")
            if len(entries) == 1:
                r_idx, row, val = entries[0]
                lbl = _row_label(table, row, r_idx)
                val_fmt = format_business_number(val, cur, is_pct)
                detail = " | ".join(f"{c}: {v}" for c, v in row.items() if v)
                ans = (
                    f"**{lbl} — {target_metric}:** **{val_fmt}** ({sheet_ref}) [1]\n\n"
                    f"- Full record: {detail} [1]"
                )
                return ans, ans, doc_id, table.page_num, table.sheet_name

            avg_s = format_business_number(mean(vals), cur, is_pct)
            med_s = format_business_number(median(vals), cur, is_pct)
            max_e = max(entries, key=lambda e: e[2])
            min_e = min(entries, key=lambda e: e[2])
            max_s = f"{format_business_number(max_e[2], cur, is_pct)} ({_row_label(table, max_e[1], max_e[0])})"
            min_s = f"{format_business_number(min_e[2], cur, is_pct)} ({_row_label(table, min_e[1], min_e[0])})"

            if is_avg or is_pct:
                ans = (
                    f"**{_metric_label('Average', target_metric)}:** **{avg_s}** (Median: {med_s}) across **{len(vals)} rows** in {sheet_ref}{filter_note} [1]\n\n"
                    f"- **Range:** Lowest {min_s} → Highest {max_s} [1]"
                )
            else:
                sum_s = format_business_number(sum(vals), cur, False)
                ans = (
                    f"**{_metric_label('Total', target_metric)}:** **{sum_s}** across **{len(vals)} rows** in {sheet_ref}{filter_note} [1]\n\n"
                    f"- **Average:** {avg_s} | **Median:** {med_s} [1]\n"
                    f"- **Range:** Lowest {min_s} → Highest {max_s} [1]"
                )
            return ans, ans, doc_id, table.page_num, table.sheet_name

    # 4b. Direct non-numeric cell lookup for a single matched entity (e.g. "What product does Claire Dubois sell?")
    if filter_desc and len(rows_filtered) == 1 and all_col_matches and not is_count:
        row = rows_filtered[0]
        target_col = all_col_matches[0][1]
        val = row.get(target_col, "").strip()
        if val:
            lbl = _row_label(table, row, 1)
            detail = " | ".join(f"{c}: {v}" for c, v in row.items() if v)
            ans = f"**{lbl} — {target_col}:** **{val}** ({sheet_ref}) [1]\n\n- Full record: {detail} [1]"
            return ans, ans, doc_id, table.page_num, table.sheet_name

    # 5. Count / Filtered Row Lookup
    if is_count or is_filter_list or filter_desc:
        count = len(rows_filtered) if filter_desc else table.total_row_count
        sample_lines = []
        for idx, r in enumerate(rows_filtered[:6], start=1):
            kv = " | ".join(f"{k}: {v}" for k, v in r.items() if v)
            sample_lines.append(f"- {kv} [1]")
        if filter_desc:
            ans = f"Found **{count} matching record(s)** in {sheet_ref}{filter_note}:\n\n" + "\n".join(sample_lines)
        else:
            ans = (
                f"**{sheet_ref}** contains **{count} data rows** across {len(table.headers)} columns "
                f"(`{', '.join(table.headers[:8])}`) [1].\n\n" + "\n".join(sample_lines[:4])
            )
        return ans, ans, doc_id, table.page_num, table.sheet_name

    return None

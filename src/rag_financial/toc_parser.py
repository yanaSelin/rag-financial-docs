"""Table of Contents parser for SEC 10-K annual reports.

Two-strategy approach:
1. TOC text parsing — finds a dedicated TOC page and extracts (section, page) pairs.
2. Page-header keyword fallback — classifies individual pages by their heading text
   when no parseable TOC exists (e.g. Corning, where "Table of Contents" is a running
   header on every page rather than a dedicated index page).

Public API: ``parse_toc(pdf_path) -> dict[int, SectionType]``
Returns a dict mapping 1-based PDF page numbers to section type strings.
Pages not covered default to ``SECTION_OTHER``.
"""

import logging
import re
from pathlib import Path

import pymupdf as fitz  # PyMuPDF

logger = logging.getLogger(__name__)

TOC_SCAN_PAGES = 15  # scan at most this many leading pages when searching for a TOC

# Section type constants — stored as chunk metadata value.
INCOME_STATEMENT = "income_statement"
BALANCE_SHEET = "balance_sheet"
CASH_FLOW = "cash_flow"
EQUITY_STATEMENT = "equity_statement"
NOTES = "notes"
MD_A = "md_a"
RISK_FACTORS = "risk_factors"
BUSINESS = "business"
SECTION_OTHER = "other"
APPENDIX = "appendix"

ALL_SECTIONS = {
    INCOME_STATEMENT, BALANCE_SHEET, CASH_FLOW, EQUITY_STATEMENT,
    NOTES, MD_A, RISK_FACTORS, BUSINESS, APPENDIX, SECTION_OTHER,
}

# ------------------------------------------------------------------
# Patterns for classifying a section name (from TOC or page header)
# Ordered most-specific first so the first match wins.
# ------------------------------------------------------------------
_SECTION_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"statements?\s+of\s+(income|operations|earnings|loss)", re.I), INCOME_STATEMENT),
    (re.compile(r"statements?\s+of\s+comprehensive\s+(income|loss)", re.I), INCOME_STATEMENT),
    (re.compile(r"consolidated\s+balance\s+sheet", re.I), BALANCE_SHEET),
    (re.compile(r"statements?\s+of\s+financial\s+position", re.I), BALANCE_SHEET),
    (re.compile(r"statements?\s+of\s+cash\s+flow", re.I), CASH_FLOW),
    (re.compile(r"statements?\s+of\s+(changes\s+in\s+)?(stockholders|shareholders|equity)", re.I), EQUITY_STATEMENT),
    (re.compile(r"notes?\s+to\s+(consolidated\s+)?financial", re.I), NOTES),
    (re.compile(r"\bnote\s+\d+", re.I), NOTES),
    (re.compile(r"management.s\s+discussion\s+and\s+analysis", re.I), MD_A),
    (re.compile(r"\bitem\s+7[^a-z]", re.I), MD_A),
    (re.compile(r"risk\s+factors", re.I), RISK_FACTORS),
    (re.compile(r"\bitem\s+1a\b", re.I), RISK_FACTORS),
    (re.compile(r"\bitem\s+1\b", re.I), BUSINESS),
]

# Patterns used for page-header keyword fallback (first 400 chars of each page).
# More lenient — no context needed, just detect the dominant section header.
_HEADER_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"consolidated\s+statements?\s+of\s+(income|operations|earnings)", re.I), INCOME_STATEMENT),
    (re.compile(r"consolidated\s+statements?\s+of\s+comprehensive", re.I), INCOME_STATEMENT),
    (re.compile(r"consolidated\s+balance\s+sheets?", re.I), BALANCE_SHEET),
    (re.compile(r"consolidated\s+statements?\s+of\s+cash\s+flows?", re.I), CASH_FLOW),
    (re.compile(r"consolidated\s+statements?\s+of\s+(changes\s+in\s+)?(stockholders|shareholders|equity)", re.I), EQUITY_STATEMENT),
    (re.compile(r"notes?\s+to\s+(consolidated\s+)?financial\s+statements?", re.I), NOTES),
    # Management's Discussion typically has this header as a standalone line
    (re.compile(r"^management.s\s+discussion\s+and\s+analysis", re.I | re.MULTILINE), MD_A),
]


def _classify_text(text: str, patterns: list[tuple[re.Pattern, str]]) -> str | None:
    for pattern, section in patterns:
        if pattern.search(text):
            return section
    return None


# ------------------------------------------------------------------
# TOC text parser
# ------------------------------------------------------------------

def _is_toc_page(text: str) -> bool:
    """Heuristic: page is a real TOC if it has ≥4 'Item N.' refs and ≥4 standalone page numbers."""
    item_count = len(re.findall(r'\bitem\s+\d+', text, re.I))
    # Standalone numbers (1–3 digits on their own line or preceded by dots/spaces)
    page_num_count = len(re.findall(r'(?:^|[\s.]{2,})(\d{1,3})\s*(?:\n|$)', text, re.MULTILINE))
    return item_count >= 4 and page_num_count >= 4


def _parse_toc_text(text: str) -> list[tuple[str, int]]:
    """Extract (section_name, page_number) pairs from TOC text.

    Handles two common layouts:
    - Inline:  ``Item 7.  Management's Discussion     32``
    - Multiline (PyMuPDF splits columns):  ``Item 7.\\nManagement's Discussion\\n32``
    """
    entries: list[tuple[str, int]] = []

    # Strategy A: section name and page number on the same line
    # e.g. "Consolidated Statements of Income .......... 48"
    # e.g. "ITEM 8  Financial Statements  43"
    inline = re.compile(
        r'^(.{8,80}?)(?:[\s.·]{2,}|(?<=\S)\s{3,})(\d{1,3})\s*$',
        re.MULTILINE,
    )
    for m in inline.finditer(text):
        name = m.group(1).strip().rstrip('.')
        page = int(m.group(2))
        if name and 2 <= page <= 500:
            entries.append((name, page))

    # Strategy B: page number alone on a line immediately after the section name
    # (common when PyMuPDF extracts columnar PDFs)
    if len(entries) < 4:
        lines = [l.strip() for l in text.splitlines()]
        i = 0
        while i < len(lines) - 1:
            current = lines[i]
            nxt = lines[i + 1]
            if current and re.match(r'^\d{1,3}$', nxt):
                page = int(nxt)
                if 2 <= page <= 500:
                    entries.append((current, page))
                i += 2
            else:
                i += 1

    return entries


def _detect_page_offset(
    pdf: fitz.Document,
    toc_entries: list[tuple[str, int]],
    toc_page_idx: int = 0,
) -> int:
    """Compute the difference between PDF physical page index and TOC logical page numbers.

    Searches for known section headers in the PDF body (skipping the TOC pages
    themselves to avoid false matches), then computes offset = physical - logical.
    Returns 0 if no reliable anchor is found.

    Args:
        pdf: Open fitz.Document.
        toc_entries: (name, logical_page) pairs from the parsed TOC text.
        toc_page_idx: 0-based index of the TOC page — search starts after this.
    """
    # Pick the highest-confidence anchors: specific financial statement headers
    anchors: list[tuple[str, int]] = []
    for name, logical_page in toc_entries:
        section = _classify_text(name, _SECTION_PATTERNS)
        if section in {INCOME_STATEMENT, BALANCE_SHEET, CASH_FLOW, NOTES}:
            anchors.append((name, logical_page))

    # Fall back to MD&A if no financial statement entries
    if not anchors:
        for name, logical_page in toc_entries:
            if _classify_text(name, _SECTION_PATTERNS) == MD_A:
                anchors.append((name, logical_page))

    if not anchors:
        return 0

    # Sort anchors by logical_page descending — deeper pages are stronger anchors
    # (less likely to appear as false positives in earlier prose).
    anchors.sort(key=lambda x: x[1], reverse=True)

    # Only search pages AFTER the TOC to avoid matching anchor text in the TOC itself.
    start_idx = toc_page_idx + 1
    search_limit = min(len(pdf), max(p for _, p in anchors) + 10)

    for physical_idx in range(start_idx, search_limit):
        page_text = pdf[physical_idx].get_text()[:500]
        for name, logical_page in anchors:
            # Use a distinctive substring from the name as the anchor key
            key = re.sub(r'\W+', ' ', name).strip()[:40]
            if key and key.lower() in page_text.lower():
                offset = (physical_idx + 1) - logical_page
                logger.debug(
                    "Offset for %s: %d (anchor '%s' at pdf p.%d, toc p.%d)",
                    getattr(pdf, 'name', '?'), offset, key, physical_idx + 1, logical_page,
                )
                return offset

    return 0


# ------------------------------------------------------------------
# Page-header keyword fallback
# ------------------------------------------------------------------

def _classify_by_headers(pdf: fitz.Document) -> dict[int, str]:
    """Classify pages by scanning their leading text for section headers.

    Used when TOC parsing fails. Returns a sparse dict — only pages whose
    header clearly matches a known section are included.
    """
    page_map: dict[int, str] = {}
    current_section: str | None = None

    for page_idx in range(len(pdf)):
        page_num = page_idx + 1
        text = pdf[page_idx].get_text()
        header_text = text[:500]

        detected = _classify_text(header_text, _HEADER_PATTERNS)
        if detected:
            current_section = detected
            page_map[page_num] = detected
        elif current_section:
            # Continue previous section until a new one starts
            page_map[page_num] = current_section

    return page_map


# ------------------------------------------------------------------
# TOC extraction helper (shared by regex and LLM paths)
# ------------------------------------------------------------------

def _extract_raw_toc(pdf: fitz.Document) -> list[tuple[str, int]] | None:
    """Extract raw (name, page) TOC entries from a PDF.

    Tries PDF bookmarks first, then text-based TOC page parsing.
    Returns None if no usable TOC is found (caller should fall back).
    """
    bookmarks = pdf.get_toc()
    if bookmarks:
        return [(title, page) for _, title, page in bookmarks]

    toc_entries: list[tuple[str, int]] = []
    last_toc_page_idx: int = 0
    for page_idx in range(min(TOC_SCAN_PAGES, len(pdf))):
        text = pdf[page_idx].get_text()
        if _is_toc_page(text):
            toc_entries.extend(_parse_toc_text(text))
            last_toc_page_idx = page_idx

    if len(toc_entries) >= 4:
        offset = _detect_page_offset(pdf, toc_entries, toc_page_idx=last_toc_page_idx)
        return [(name, page + offset) for name, page in toc_entries]

    return None


_LLM_SPECIFICITY: dict[str, int] = {
    INCOME_STATEMENT: 10, BALANCE_SHEET: 10, CASH_FLOW: 10,
    EQUITY_STATEMENT: 10, NOTES: 9, MD_A: 8,
    RISK_FACTORS: 7, BUSINESS: 6, SECTION_OTHER: 1, APPENDIX: 0,
}


def _build_page_map_llm(
    classified: list[tuple[str, int, str]],
    total_pages: int,
) -> dict[int, str]:
    """Build page→section dict from LLM-classified TOC entries.

    Same propagation logic as _build_page_map: each page inherits the section
    of the closest preceding TOC entry.

    When multiple entries share a page, the most specific financial section wins
    (income_statement > notes > appendix) so that e.g. "Financial Statements" on
    the same page as "Changes in Accountants" correctly gets section=notes.
    """
    typed: list[tuple[int, str]] = [
        (page, section)
        for _, page, section in classified
        if 1 <= page <= total_pages
    ]
    if not typed:
        return {}

    typed.sort(key=lambda x: x[0])

    # Deduplicate same-page entries — keep the most informative section type.
    page_to_section: dict[int, str] = {}
    for page, section in typed:
        existing = page_to_section.get(page)
        if existing is None or _LLM_SPECIFICITY.get(section, 0) > _LLM_SPECIFICITY.get(existing, 0):
            page_to_section[page] = section

    anchors = sorted(page_to_section.items())
    result: dict[int, str] = {}
    for i, (start, section) in enumerate(anchors):
        end = anchors[i + 1][0] - 1 if i + 1 < len(anchors) else total_pages
        for p in range(start, end + 1):
            result[p] = section
        result[start] = page_to_section[start]

    return result


# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------

def parse_toc_llm(pdf_path: Path, svc) -> dict[int, str]:
    """LLM-backed TOC classification: one LLM call per document.

    Extracts TOC entries using the existing strategies, then asks the LLM to
    assign each entry to a section type (including ``appendix`` for exhibits and
    schedules that regex patterns miss). Falls back to regex-based ``parse_toc``
    when TOC extraction fails or the LLM call errors.

    Args:
        pdf_path: Path to the PDF file.
        svc: IngestionLLMService instance used for the classification call.

    Returns:
        Dict mapping 1-based page numbers to section type strings.
    """
    with fitz.open(pdf_path) as pdf:
        total_pages = len(pdf)
        raw_entries = _extract_raw_toc(pdf)

    if raw_entries is None:
        logger.warning("No TOC found in %s — falling back to keyword classifier", pdf_path.name)
        return parse_toc(pdf_path)

    classified = svc.classify_toc(raw_entries)
    if not classified:
        logger.warning("LLM TOC classification failed for %s — falling back to regex", pdf_path.name)
        return parse_toc(pdf_path)

    with fitz.open(pdf_path) as pdf:
        total_pages = len(pdf)

    page_map = _fill_other(_build_page_map_llm(classified, total_pages), total_pages)

    # Supplementary pass: upgrade pages whose content has a clear financial statement
    # header but whose section was assigned a broad catch-all label by TOC propagation.
    #
    # Upgradeable sources: SECTION_OTHER (no match at all), MD_A and NOTES (catch-all
    # in sparse-TOC documents like PEPSICO/COCACOLA where the TOC has no sub-entries
    # for individual financial statements).
    #
    # Upgradeable targets: the four specific financial statement types only.
    # We never upgrade to broad sections (md_a, notes) or touch appendix.
    _FINANCIAL_STATEMENT_SECTIONS = {INCOME_STATEMENT, BALANCE_SHEET, CASH_FLOW, EQUITY_STATEMENT}
    _UPGRADEABLE_SOURCES = {SECTION_OTHER, MD_A, NOTES}

    upgradeable_pages = {p for p, s in page_map.items() if s in _UPGRADEABLE_SOURCES}
    if upgradeable_pages:
        with fitz.open(pdf_path) as pdf:
            header_map = _classify_by_headers(pdf)
        upgraded = 0
        for page_num, section in header_map.items():
            if page_num in upgradeable_pages and section in _FINANCIAL_STATEMENT_SECTIONS:
                page_map[page_num] = section
                upgraded += 1
        if upgraded:
            logger.debug(
                "Header scan upgraded %d pages in %s (from md_a/notes/other → financial statements)",
                upgraded, pdf_path.name,
            )

    logger.info(
        "LLM TOC classified %s: %d entries, %d pages mapped (sections: %s)",
        pdf_path.name,
        len(classified),
        len(page_map),
        sorted({s for s in page_map.values()}),
    )
    return page_map


def parse_toc(pdf_path: Path) -> dict[int, str]:
    """Parse a 10-K PDF and return a page → section-type mapping.

    Strategy:
    1. Try PyMuPDF embedded bookmarks (get_toc()).
    2. Scan first 15 pages for a text-based TOC page.
    3. Fall back to page-header keyword classification.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        Dict mapping 1-based page numbers to section type strings.
        All pages not covered receive ``SECTION_OTHER``.
    """
    with fitz.open(pdf_path) as pdf:
        total_pages = len(pdf)

        # --- Strategy 1: embedded PDF bookmarks ---
        bookmarks = pdf.get_toc()
        if bookmarks:
            entries = [(title, page) for _, title, page in bookmarks]
            page_map = _build_page_map(entries, total_pages)
            if page_map:
                logger.info("TOC from bookmarks for %s: %d pages classified", pdf_path.name, len(page_map))
                return _fill_other(page_map, total_pages)

        # --- Strategy 2: text-based TOC page ---
        toc_entries: list[tuple[str, int]] = []
        last_toc_page_idx: int = 0
        for page_idx in range(min(TOC_SCAN_PAGES, total_pages)):
            text = pdf[page_idx].get_text()
            if _is_toc_page(text):
                toc_entries.extend(_parse_toc_text(text))
                last_toc_page_idx = page_idx

        if len(toc_entries) >= 4:
            offset = _detect_page_offset(pdf, toc_entries, toc_page_idx=last_toc_page_idx)
            adjusted = [(name, page + offset) for name, page in toc_entries]
            page_map = _build_page_map(adjusted, total_pages)
            if page_map:
                logger.info(
                    "TOC from text (offset=%d) for %s: %d pages classified",
                    offset, pdf_path.name, len(page_map),
                )
                return _fill_other(page_map, total_pages)

        # --- Strategy 3: page-header keyword fallback ---
        logger.warning("No parseable TOC in %s — using page-header keyword fallback", pdf_path.name)
        page_map = _classify_by_headers(pdf)
        return _fill_other(page_map, total_pages)


def _build_page_map(
    entries: list[tuple[str, int]],
    total_pages: int,
) -> dict[int, str]:
    """Build a page→section dict from a flat list of (name, page_number) entries.

    Each page belongs to the section of the closest preceding entry that has a
    known section type. More specific entries (e.g. 'Consolidated Statements of
    Income') override broader Item-level entries (e.g. 'Item 8').
    """
    typed: list[tuple[int, str]] = []
    for name, page in entries:
        if not (1 <= page <= total_pages + 5):
            continue
        page = min(page, total_pages)
        section = _classify_text(name, _SECTION_PATTERNS)
        if section:
            typed.append((page, section))

    if not typed:
        return {}

    # Sort by page; resolve ties by keeping the more specific section type
    _specificity = {
        INCOME_STATEMENT: 10, BALANCE_SHEET: 10, CASH_FLOW: 10,
        EQUITY_STATEMENT: 10, NOTES: 9, MD_A: 8,
        RISK_FACTORS: 7, BUSINESS: 6, SECTION_OTHER: 0,
    }
    typed.sort(key=lambda x: (x[0], _specificity.get(x[1], 0)))

    # Deduplicate: if same page has multiple sections, keep most specific
    page_to_section: dict[int, str] = {}
    for page, section in typed:
        existing = page_to_section.get(page)
        if existing is None or _specificity.get(section, 0) > _specificity.get(existing, 0):
            page_to_section[page] = section

    # Propagate: pages between two anchors inherit the earlier anchor's section
    anchors = sorted(page_to_section.items())
    result: dict[int, str] = {}
    for i, (start, section) in enumerate(anchors):
        end = anchors[i + 1][0] - 1 if i + 1 < len(anchors) else total_pages
        for p in range(start, end + 1):
            if p not in result:
                result[p] = section
        result[start] = page_to_section[start]  # explicit anchor always wins

    return result


def _fill_other(page_map: dict[int, str], total_pages: int) -> dict[int, str]:
    """Ensure every page 1..total_pages has an entry; missing pages get SECTION_OTHER."""
    return {p: page_map.get(p, SECTION_OTHER) for p in range(1, total_pages + 1)}

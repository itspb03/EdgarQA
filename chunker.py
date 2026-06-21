"""
SEC 10-K Filing Parser & Chunker
=================================
Step 1 of the Caliper Lab QA Pipeline.

Parses any SEC 10-K HTML filing (from SEC EDGAR) into structured,
semantically meaningful chunks suitable for downstream QA generation.

Fully dynamic — works with any company/filing, not just NVIDIA.

Usage:
    python chunker.py --input filing.html --output chunks.json
    python chunker.py --input filing.html --output chunks.json --eval
    python chunker.py --input filing.html --output chunks.json --eval --eval-output report.json
"""

import re
import json
import argparse
import logging
import hashlib
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional
from datetime import datetime, timezone

from bs4 import BeautifulSoup

# ──────────────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────
# Tuneable constants
# ──────────────────────────────────────────────────────────────────────
MAX_CHUNK_WORDS = 500     # Hard ceiling; oversized chunks get paragraph-split
MIN_CHUNK_WORDS = 40      # Discard stubs below this threshold


# ──────────────────────────────────────────────────────────────────────
# Data model
# ──────────────────────────────────────────────────────────────────────
@dataclass
class Chunk:
    chunk_id: str          # Stable 12-char hash
    company: str
    filing_period: str     # e.g. "FY2026"
    part: str              # "Part I" | "Part II" | …
    item_number: str       # "Item 1A"
    item_title: str        # "Risk Factors"
    subsection: str        # Sub-heading within the item (may be empty)
    chunk_index: int       # 0-based position within this item
    text: str              # Cleaned prose text
    word_count: int = 0
    char_count: int = 0
    has_numeric_data: bool = False
    has_table_data: bool = False
    section_type: str = ""
    source_lines: list = field(default_factory=list)  # [start_line, end_line]

    def __post_init__(self):
        self.word_count = len(self.text.split())
        self.char_count = len(self.text)
        self.has_numeric_data = bool(
            re.search(r"\$[\d,]+|\d+[\.,]\d+\s*%|\b\d{4,}\b", self.text)
        )


# ──────────────────────────────────────────────────────────────────────
# 10-K structure constants
# ──────────────────────────────────────────────────────────────────────
PART_PATTERN = re.compile(r"^(Part\s+[IVX]+)\s*$", re.IGNORECASE)
ITEM_PATTERN = re.compile(r"^(Item\s+(\d+[A-Z]?)\.?)\s*(.*)?$", re.IGNORECASE)

SECTION_TYPE_MAP = {
    "1":   "business_overview",
    "1a":  "risk_factors",
    "1b":  "staff_comments",
    "1c":  "cybersecurity",
    "2":   "properties",
    "3":   "legal_proceedings",
    "4":   "mine_safety",
    "5":   "equity_market_info",
    "6":   "reserved",
    "7":   "mda",
    "7a":  "market_risk",
    "8":   "financial_statements_ref",
    "9":   "accountant_changes",
    "9a":  "controls_procedures",
    "9b":  "other_info",
    "9c":  "foreign_jurisdictions",
    "10":  "directors_governance",
    "11":  "executive_compensation",
    "12":  "security_ownership",
    "13":  "related_transactions",
    "14":  "accountant_fees",
    "15":  "financial_statements",    # Actual financials usually land here
    "16":  "form_summary",
}

# Lines to always discard
NOISE_PATTERNS = [
    re.compile(r"^Table of Contents$", re.IGNORECASE),
    re.compile(r"^\d+$"),                            # lone page numbers
    re.compile(r"^[•\-–—*·\ufffd☐☒]+$"),            # bullet/checkbox chars only
    re.compile(r"^F-\d+$"),                          # financial statement page refs
    re.compile(r"^Page$", re.IGNORECASE),
    re.compile(r"^(See|Refer to) accompanying", re.IGNORECASE),
    re.compile(r"^\(In millions", re.IGNORECASE),    # table header boilerplate
]

SUBSEC_HEADER_RE = re.compile(r"^[A-Z][A-Za-z0-9 ,&\-'/()\[\]]+$")


# ──────────────────────────────────────────────────────────────────────
# HTML → text extraction
# ──────────────────────────────────────────────────────────────────────
def _load_soup(html_path: Path) -> tuple[BeautifulSoup, str]:
    """Load HTML file and return (soup, raw_html)."""
    log.info(f"Reading {html_path}  ({html_path.stat().st_size / 1024:.0f} KB) …")
    with open(html_path, "r", encoding="utf-8", errors="replace") as fh:
        raw_html = fh.read()
    return BeautifulSoup(raw_html, "html.parser"), raw_html


def extract_text_lines(html_path: Path, soup: Optional[BeautifulSoup] = None) -> list[str]:
    """
    Parse HTML, strip XBRL/iXBRL metadata, return cleaned non-empty lines.
    Handles the split-word artefacts common in iXBRL-tagged SEC filings
    by stitching adjacent short tokens back together.
    Pass a pre-parsed BeautifulSoup object to avoid double-parsing.
    """
    if soup is None:
        soup, _ = _load_soup(html_path)

    # Remove invisible XBRL metadata block
    for tag in soup.find_all(re.compile(r"^ix:", re.I)):
        tag.decompose()

    body = soup.find("body") or soup
    raw_text = body.get_text(separator="\n")

    # Normalise common unicode artefacts
    raw_text = (
        raw_text
        .replace("\u00a0", " ")    # non-breaking space
        .replace("\ufffd", "'")    # replacement char → apostrophe
        .replace("\u2019", "'")    # right single quote
        .replace("\u2018", "'")
        .replace("\u2022", "•")    # bullet
        .replace("\u00b7", "•")
    )

    lines = [ln.strip() for ln in raw_text.split("\n")]
    lines = [ln for ln in lines if ln]

    # Stitch adjacent iXBRL word-fragments split by inline tags.
    # e.g. "NVIDIA CORP" + "ORATION" → "NVIDIA CORPORATION"
    stitched: list[str] = []
    i = 0
    while i < len(lines):
        cur = lines[i]
        if (
            i + 1 < len(lines)
            and len(cur) <= 12
            and len(lines[i + 1]) <= 12
            and re.match(r"^[A-Za-z0-9]+$", cur)
            and re.match(r"^[A-Za-z0-9]+$", lines[i + 1])
            and not ITEM_PATTERN.match(cur)
            and not PART_PATTERN.match(cur)
        ):
            stitched.append(cur + lines[i + 1])
            i += 2
        else:
            stitched.append(cur)
            i += 1

    log.info(f"  {len(stitched):,} cleaned lines (after stitching)")
    return stitched


# ──────────────────────────────────────────────────────────────────────
# Metadata extraction (company name, fiscal period)
# ──────────────────────────────────────────────────────────────────────
def extract_metadata(lines: list[str], soup: Optional[BeautifulSoup] = None) -> dict:
    """
    Detect company name and fiscal period.

    Strategy (in priority order):
      1. iXBRL DEI inline tags — precise, machine-readable (present in all
         modern SEC EDGAR filings).  Tags: dei:EntityRegistrantName and
         dei:DocumentPeriodEndDate.
      2. Cover-page text scan — fallback for older plain-HTML filings.
    """
    company = "Unknown Company"
    period = "Unknown Period"

    # ── Priority 1: iXBRL DEI tags ────────────────────────────────────
    # Modern SEC EDGAR filings embed machine-readable metadata in
    # ix:nonnumeric / ix:nonfraction tags. With html.parser the colon in
    # the tag name is preserved, so we can search by 'name' attribute.
    if soup is not None:
        # Company name — dei:EntityRegistrantName
        name_tag = (
            soup.find("ix:nonnumeric", attrs={"name": re.compile(r"EntityRegistrantName", re.I)})
            or soup.find(attrs={"name": re.compile(r"EntityRegistrantName", re.I)})
        )
        if name_tag:
            candidate = name_tag.get_text(separator="", strip=True)
            if candidate and len(candidate) > 2:
                company = candidate

        # Period end date — dei:DocumentPeriodEndDate
        period_tag = (
            soup.find("ix:nonnumeric", attrs={"name": re.compile(r"DocumentPeriodEndDate", re.I)})
            or soup.find(attrs={"name": re.compile(r"DocumentPeriodEndDate", re.I)})
        )
        if period_tag:
            raw_date = period_tag.get_text(separator=" ", strip=True)
            yr = re.search(r"\b(20\d{2})\b", raw_date)
            if yr:
                period = f"FY{yr.group(1)}"

        # Fallback: fiscal year focus integer (always present)
        if period == "Unknown Period":
            yr_tag = (
                soup.find("ix:nonnumeric", attrs={"name": re.compile(r"DocumentFiscalYearFocus", re.I)})
                or soup.find(attrs={"name": re.compile(r"DocumentFiscalYearFocus", re.I)})
            )
            if yr_tag:
                yr_text = yr_tag.get_text(strip=True)
                if re.match(r"^\d{4}$", yr_text):
                    period = f"FY{yr_text}"

    # ── Priority 2: cover-page text scan (fallback) ───────────────────
    if company == "Unknown Company" or period == "Unknown Period":
        cover_start = 0
        for i, ln in enumerate(lines):
            if "UNITED STATES" in ln or "SECURITIES AND EXCHANGE" in ln:
                cover_start = i
                break
        cover_lines = lines[cover_start : cover_start + 250]

        if period == "Unknown Period":
            for i, ln in enumerate(cover_lines):
                if re.search(r"fiscal year ended|for the year ended|period ended", ln, re.I):
                    window = " ".join(cover_lines[i : i + 6])
                    m = re.search(
                        r"(?:fiscal year ended|for the year ended|period ended)\s+"
                        r"([A-Za-z]+\s*\d{1,2}[,\s]*\d{4})",
                        window, re.I,
                    )
                    if m:
                        yr = re.search(r"\d{4}", m.group(1))
                        period = f"FY{yr.group()}" if yr else m.group(1).strip()
                    else:
                        # Grab any year in the vicinity
                        yrs = re.findall(r"\b(20\d{2})\b", window)
                        if yrs:
                            period = f"FY{yrs[-1]}"
                    break

        if company == "Unknown Company":
            for i, ln in enumerate(cover_lines):
                if "Exact name of registrant" in ln and i > 0:
                    for cand in reversed(cover_lines[max(0, i - 3) : i]):
                        cand = cand.strip()
                        if len(cand) > 3 and not re.search(
                            r"FORM|COMMISSION|EXCHANGE|SECURITIES|ANNUAL|TRANSITION", cand, re.I
                        ):
                            company = cand
                            break
                    break

    log.info(f"  Company  : {company}")
    log.info(f"  Period   : {period}")
    return {"company": company, "filing_period": period}


# ──────────────────────────────────────────────────────────────────────
# Section boundary detection
# ──────────────────────────────────────────────────────────────────────
def detect_section_boundaries(lines: list[str]) -> list[dict]:
    """
    Scan every line for PART and ITEM headers.
    De-duplicates Table-of-Contents entries by keeping only the last
    occurrence of each Item (the actual content section, not the ToC listing).
    """
    raw_bounds: list[dict] = []
    current_part = ""

    for idx, line in enumerate(lines):
        pm = PART_PATTERN.match(line)
        if pm:
            current_part = _normalise_part(pm.group(1))
            raw_bounds.append({
                "line": idx, "type": "part",
                "part": current_part,
                "item_number": "", "item_title": "", "item_key": "",
            })
            continue

        im = ITEM_PATTERN.match(line)
        if im:
            item_raw = im.group(2).strip()             # "1A"
            item_key = item_raw.lower().replace(" ", "")
            title_raw = (im.group(3) or "").strip()

            # Title sometimes on the very next line
            if not title_raw and idx + 1 < len(lines):
                nxt = lines[idx + 1].strip()
                if nxt and not ITEM_PATTERN.match(nxt) and not PART_PATTERN.match(nxt):
                    title_raw = nxt

            raw_bounds.append({
                "line": idx, "type": "item",
                "part": current_part,
                "item_number": f"Item {item_raw}",
                "item_title": title_raw,
                "item_key": item_key,
            })

    # Keep only the last occurrence of each item (strip ToC duplicates)
    last_of_item: dict[str, int] = {}
    for i, b in enumerate(raw_bounds):
        if b["type"] == "item":
            last_of_item[b["item_number"]] = i

    final: list[dict] = []
    last_set = set(last_of_item.values())
    for i, b in enumerate(raw_bounds):
        if b["type"] == "part" or (b["type"] == "item" and i in last_set):
            final.append(b)

    log.info(f"Detected {len(final)} section boundaries")
    return final


def _normalise_part(raw: str) -> str:
    roman = {"i": "Part I", "ii": "Part II", "iii": "Part III", "iv": "Part IV"}
    stripped = re.sub(r"^part\s*", "", raw.strip(), flags=re.IGNORECASE).lower()
    return roman.get(stripped, f"Part {raw.strip()}")


# ──────────────────────────────────────────────────────────────────────
# Subsection heading detection
# ──────────────────────────────────────────────────────────────────────
def _is_noise(line: str) -> bool:
    return any(p.match(line) for p in NOISE_PATTERNS)


def _is_subsection_header(line: str, lines: list[str], idx: int) -> bool:
    """
    Heuristic: a line is a sub-heading when it:
      - Is 10–120 characters
      - Starts with an uppercase letter, no lowercase start
      - Does not end with a period (not a complete sentence)
      - Contains no financial symbols like $ % ( ) that suggest data rows
      - Matches a title-case / all-caps pattern
      - Is followed (within 3 lines) by a longer body-text line
    """
    if not (10 <= len(line) <= 120):
        return False
    if line[0].islower():
        return False
    if line.endswith(".") and len(line) > 60:
        return False
    if re.search(r"[$%()\d]{3,}", line):
        return False
    if not SUBSEC_HEADER_RE.match(line):
        return False
    # Look ahead: body text should follow
    for j in range(idx + 1, min(idx + 4, len(lines))):
        nxt = lines[j].strip()
        if nxt and not _is_noise(nxt):
            return len(nxt) > len(line)
    return False


def detect_subsections(lines: list[str], start: int, end: int) -> list[dict]:
    return [
        {"line": idx, "title": lines[idx]}
        for idx in range(start, end)
        if not _is_noise(lines[idx])
        and _is_subsection_header(lines[idx], lines, idx)
    ]


# ──────────────────────────────────────────────────────────────────────
# Text chunking
# ──────────────────────────────────────────────────────────────────────
def _split_on_sentences(text: str, max_words: int) -> list[str]:
    """Split text into sub-chunks no larger than max_words (sentence-boundary split)."""
    if len(text.split()) <= max_words:
        return [text]

    sentences = re.split(r"(?<=[.!?])\s+", text)
    result: list[str] = []
    current: list[str] = []
    cur_words = 0

    for sent in sentences:
        sw = len(sent.split())
        if cur_words + sw > max_words and current:
            result.append(" ".join(current))
            current = [sent]
            cur_words = sw
        else:
            current.append(sent)
            cur_words += sw

    if current:
        result.append(" ".join(current))
    return result


def _make_chunk_id(company: str, period: str, item: str, idx: int) -> str:
    raw = f"{company}::{period}::{item}::{idx}"
    return hashlib.md5(raw.encode()).hexdigest()[:12]


def chunk_item(
    lines: list[str],
    item_start: int,
    item_end: int,
    item_number: str,
    item_title: str,
    part: str,
    item_key: str,
    company: str,
    filing_period: str,
) -> list[Chunk]:
    """
    Chunk a single 10-K Item into semantically bounded pieces:
      1. Split on detected subsection headings.
      2. Reassemble each slice as prose (join non-noise lines).
      3. If any slice exceeds MAX_CHUNK_WORDS, sentence-split it.
      4. Discard chunks below MIN_CHUNK_WORDS.
    """
    section_type = SECTION_TYPE_MAP.get(item_key, "other")
    subsections = detect_subsections(lines, item_start + 1, item_end)

    # Build (start, end, sub_title) slices
    if not subsections:
        intervals: list[tuple[int, int, str]] = [(item_start, item_end, "")]
    else:
        intervals = [(item_start, subsections[0]["line"], "")]
        for i, sub in enumerate(subsections):
            sub_end = (
                subsections[i + 1]["line"] if i + 1 < len(subsections) else item_end
            )
            intervals.append((sub["line"], sub_end, sub["title"]))

    chunks: list[Chunk] = []
    chunk_idx = 0

    for sl, el, sub_title in intervals:
        # Gather and clean lines for this slice
        raw_lines = [
            lines[i] for i in range(sl, el)
            if not _is_noise(lines[i])
        ]
        text = re.sub(r"\s{2,}", " ", " ".join(raw_lines)).strip()

        if len(text.split()) < MIN_CHUNK_WORDS:
            continue

        for sub_text in _split_on_sentences(text, MAX_CHUNK_WORDS):
            if len(sub_text.split()) < MIN_CHUNK_WORDS:
                continue
            chunk = Chunk(
                chunk_id=_make_chunk_id(company, filing_period, item_number, chunk_idx),
                company=company,
                filing_period=filing_period,
                part=part,
                item_number=item_number,
                item_title=item_title,
                subsection=sub_title,
                chunk_index=chunk_idx,
                text=sub_text,
                section_type=section_type,
                source_lines=[sl, el],
            )
            chunks.append(chunk)
            chunk_idx += 1

    return chunks


# ──────────────────────────────────────────────────────────────────────
# Pipeline orchestrator
# ──────────────────────────────────────────────────────────────────────
def parse_and_chunk(html_path: Path) -> list[Chunk]:
    """Full Step-1 pipeline: HTML → list[Chunk]"""
    soup, _ = _load_soup(html_path)
    # CRITICAL: extract_metadata must run BEFORE extract_text_lines because
    # extract_text_lines strips the ix: namespace tags that contain DEI metadata.
    meta = extract_metadata([], soup=soup)
    lines = extract_text_lines(html_path, soup=soup)
    company = meta["company"]
    period = meta["filing_period"]

    boundaries = detect_section_boundaries(lines)
    if not boundaries:
        raise ValueError("No section boundaries found — may not be a valid 10-K HTML")

    all_chunks: list[Chunk] = []
    current_part = ""

    for i, bound in enumerate(boundaries):
        if bound["type"] == "part":
            current_part = bound["part"]
            continue

        # Determine end line of this item
        item_end = len(lines)
        for j in range(i + 1, len(boundaries)):
            if boundaries[j]["type"] in ("part", "item"):
                item_end = boundaries[j]["line"]
                break

        item_chunks = chunk_item(
            lines=lines,
            item_start=bound["line"],
            item_end=item_end,
            item_number=bound["item_number"],
            item_title=bound["item_title"],
            part=bound.get("part", current_part),
            item_key=bound.get("item_key", ""),
            company=company,
            filing_period=period,
        )
        all_chunks.extend(item_chunks)
        log.info(
            f"  {bound['item_number']:10s}  "
            f"'{bound['item_title'][:45]:45s}'  ->  {len(item_chunks):3d} chunks"
        )

    log.info(f"Total chunks: {len(all_chunks)}")
    return all_chunks


# ──────────────────────────────────────────────────────────────────────
# Evaluation Framework
# ──────────────────────────────────────────────────────────────────────
class ChunkEvaluator:
    """
    Evaluates chunk quality across multiple dimensions.

    Metrics:
      total_chunks            – raw count
      coverage_score          – fraction of 4 core sections present (0–1)
      avg_words_per_chunk     – targeting 150–400 for good QA generation
      word_distribution_std   – lower = more uniform chunks
      short_chunk_ratio       – fraction below MIN_CHUNK_WORDS (want < 10 %)
      oversized_chunk_ratio   – fraction > 1.5×MAX_CHUNK_WORDS (want < 5 %)
      numeric_chunk_ratio     – fraction with financial data (healthy: 30–70 %)
      dedup_ratio             – near-duplicate chunks (want ~0 %)
      section_coverage        – per-Item chunk counts
      composite_score         – 0–100 summary score
      grade                   – A / B / C / D / F
      checks                  – list of pass/fail diagnostic assertions
    """

    # Core sections a complete 10-K must contain
    REQUIRED_ITEMS = {
        "1":   "Business",
        "1a":  "Risk Factors",
        "7":   "MD&A",
        "15":  "Financial Statements",
    }

    def evaluate(self, chunks: list[Chunk]) -> dict:
        if not chunks:
            return {"error": "No chunks to evaluate"}

        words = [c.word_count for c in chunks]
        total = len(chunks)

        # Per-section counts
        section_counts: dict[str, int] = {}
        for c in chunks:
            section_counts[c.item_number] = section_counts.get(c.item_number, 0) + 1

        # Core coverage
        found_keys = {
            re.sub(r"Item\s+", "", k, flags=re.I).lower().strip()
            for k in section_counts
        }
        required_keys = set(self.REQUIRED_ITEMS)
        coverage_score = len(found_keys & required_keys) / len(required_keys)

        avg_words = sum(words) / total
        std_words = (sum((w - avg_words) ** 2 for w in words) / total) ** 0.5
        short_ratio = sum(1 for w in words if w < MIN_CHUNK_WORDS) / total
        over_ratio = sum(1 for w in words if w > MAX_CHUNK_WORDS * 1.5) / total
        numeric_ratio = sum(1 for c in chunks if c.has_numeric_data) / total

        # Near-duplicate detection (first 200 chars as fingerprint)
        seen: set[str] = set()
        dupes = 0
        for c in chunks:
            sig = c.text[:200]
            if sig in seen:
                dupes += 1
            seen.add(sig)
        dedup_ratio = dupes / total

        # Composite score (0–100)
        score = (
            coverage_score * 35
            + (1 - short_ratio) * 20
            + (1 - over_ratio) * 15
            + (1 - dedup_ratio) * 10
            + min(numeric_ratio, 0.6) / 0.6 * 10
            + min(total / 200, 1.0) * 10  # reward scale; 200+ chunks is great
        )
        grade = (
            "A" if score >= 85 else
            "B" if score >= 70 else
            "C" if score >= 55 else
            "D" if score >= 40 else "F"
        )

        results = {
            "total_chunks": total,
            "coverage_score": round(coverage_score, 3),
            "expected_sections_found": sorted(found_keys & required_keys),
            "expected_sections_missing": sorted(required_keys - found_keys),
            "avg_words_per_chunk": round(avg_words, 1),
            "word_distribution_std": round(std_words, 1),
            "min_words": min(words),
            "max_words": max(words),
            "short_chunk_ratio": round(short_ratio, 3),
            "oversized_chunk_ratio": round(over_ratio, 3),
            "numeric_chunk_ratio": round(numeric_ratio, 3),
            "dedup_ratio": round(dedup_ratio, 3),
            "section_coverage": section_counts,
            "composite_score": round(score, 1),
            "grade": grade,
            "checks": self._run_checks(
                chunks, total, coverage_score,
                short_ratio, over_ratio, dedup_ratio, avg_words
            ),
        }
        return results

    def _run_checks(
        self, chunks, total, coverage, short_r, over_r, dedup_r, avg_words
    ) -> list[dict]:
        checks = [
            {
                "name": "minimum_chunk_count",
                "passed": total >= 100,
                "detail": f"{total} chunks (target >= 100 for QA pipeline)",
            },
            {
                "name": "core_section_coverage",
                "passed": coverage >= 0.75,
                "detail": f"Coverage {coverage:.0%} - need >= 75%",
            },
            {
                "name": "avg_chunk_size_healthy",
                "passed": 100 <= avg_words <= 500,
                "detail": f"Avg {avg_words:.0f} words/chunk (healthy: 100-500)",
            },
            {
                "name": "low_short_chunk_ratio",
                "passed": short_r < 0.10,
                "detail": f"{short_r:.1%} chunks under {MIN_CHUNK_WORDS} words (want < 10%)",
            },
            {
                "name": "low_oversized_ratio",
                "passed": over_r < 0.05,
                "detail": f"{over_r:.1%} chunks over {int(MAX_CHUNK_WORDS*1.5)} words (want < 5%)",
            },
            {
                "name": "no_duplicate_chunks",
                "passed": dedup_r < 0.02,
                "detail": f"Duplicate ratio {dedup_r:.2%} (want < 2%)",
            },
            {
                "name": "company_detected",
                "passed": chunks[0].company != "Unknown Company",
                "detail": f"Company: {chunks[0].company}",
            },
            {
                "name": "period_detected",
                "passed": chunks[0].filing_period != "Unknown Period",
                "detail": f"Period: {chunks[0].filing_period}",
            },
        ]
        return checks

    def print_report(self, results: dict) -> None:
        W = 62
        print()
        print("=" * W)
        print("  CHUNKER EVALUATION REPORT")
        print("=" * W)
        print(f"  Total chunks        : {results['total_chunks']}")
        print(f"  Core coverage       : {results['coverage_score']:.0%}")
        print(f"  Avg words / chunk   : {results['avg_words_per_chunk']:.0f}"
              f"  (std = {results['word_distribution_std']:.0f})")
        print(f"  Word range          : {results['min_words']} - {results['max_words']}")
        print(f"  Short chunks        : {results['short_chunk_ratio']:.1%}")
        print(f"  Oversized chunks    : {results['oversized_chunk_ratio']:.1%}")
        print(f"  Numeric content     : {results['numeric_chunk_ratio']:.1%}")
        print(f"  Duplicate ratio     : {results['dedup_ratio']:.2%}")
        print(f"  Composite score     : {results['composite_score']} / 100")
        print(f"  Grade               : {results['grade']}")
        if results.get("expected_sections_missing"):
            print(f"  Missing sections    : {', '.join(results['expected_sections_missing'])}")
        print()
        print("  Quality checks:")
        all_pass = True
        for chk in results["checks"]:
            icon = "PASS" if chk["passed"] else "FAIL"
            all_pass = all_pass and chk["passed"]
            print(f"    [{icon:4s}] {chk['name']:35s}  {chk['detail']}")
        print()
        print("  Section breakdown:")
        for item, cnt in sorted(results["section_coverage"].items()):
            bar = "#" * min(cnt, 40)
            print(f"    {item:12s}: {cnt:4d}  {bar}")
        print()
        print("=" * W)
        print(f"  Overall result : {'PASS' if all_pass else 'NEEDS REVIEW'}")
        print("=" * W)
        print()


# ──────────────────────────────────────────────────────────────────────
# I/O helpers
# ──────────────────────────────────────────────────────────────────────
def save_chunks(chunks: list[Chunk], output_path: Path) -> None:
    payload = {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "total_chunks": len(chunks),
            "company": chunks[0].company if chunks else "",
            "filing_period": chunks[0].filing_period if chunks else "",
            "chunker_version": "1.1.0",
            "max_chunk_words": MAX_CHUNK_WORDS,
            "min_chunk_words": MIN_CHUNK_WORDS,
        },
        "chunks": [asdict(c) for c in chunks],
    }
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    log.info(f"Saved {len(chunks)} chunks -> {output_path}")


def save_eval(results: dict, output_path: Path) -> None:
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    log.info(f"Saved eval report -> {output_path}")


# ──────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parse & chunk any SEC 10-K HTML filing (Step 1 of QA pipeline).",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--input",       default="data/nvdia-10k_filing.html", help="Path to 10-K HTML file")
    parser.add_argument("--output",      default="chunks.json", help="Output chunk JSON")
    parser.add_argument("--eval",        action="store_true",   help="Run evaluation")
    parser.add_argument("--eval-output", default="eval_report.json",
                        help="Path for eval report JSON")
    args = parser.parse_args()

    html_path = Path(args.input)
    if not html_path.exists():
        raise FileNotFoundError(f"File not found: {html_path}")

    chunks = parse_and_chunk(html_path)
    save_chunks(chunks, Path(args.output))

    if args.eval:
        evaluator = ChunkEvaluator()
        results = evaluator.evaluate(chunks)
        evaluator.print_report(results)
        save_eval(results, Path(args.eval_output))


if __name__ == "__main__":
    main()

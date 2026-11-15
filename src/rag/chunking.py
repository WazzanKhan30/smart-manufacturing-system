"""Cleaning and chunking of extracted PDF pages. Chunks never cross a page."""
from __future__ import annotations

import re
import unicodedata

WINDOW_WORDS = 150
STEP_WORDS = 120
MIN_PAGE_WORDS = 20

# Running headers seen in the extraction output (page number varies).
HEADER_PATTERNS = [
    r"Sensors 2024, 24, 454 \d+ of 17",
    r"Sensors 2024, 24, x FOR PEER REVIEW \d+ of 18",
    r"Appl\. Sci\. 2022, 12, 9658 \d+ of 16",
    r"Appl\. Sci\. 2022, 12, x FOR PEER REVIEW \d+ of 17",
    r"ModTech 2021 IOP Conf\. Series: Materials Science and Engineering 1182 "
    r"\(2021\) 012028 IOP Publishing doi:10\.1088/1757-899X/1182/1/012028 \d+",
]
_HEADER_RES = [re.compile(p) for p in HEADER_PATTERNS]

# Pages that are not article content (PDF page numbers, 1-based).
SKIP_PAGES = {"gwiazda_2021": {1}}  # IOP cover page with other papers' titles

# PDF page where the reference list starts (seen in the chunk check).
# On that page the text is cut at the first "References"; later pages are dropped.
REFERENCES_START = {"gwiazda_2021": 8, "matania_2024": 14, "hou_2022": 15}

_HYPHEN_BREAK = re.compile(r"(?<=[a-z])- (?=[a-z])")


def clean_text(text: str) -> tuple[str, int]:
    """Normalise unicode and whitespace, join hyphenated line breaks, remove headers.

    Returns (clean text, number of headers removed).
    """
    text = " ".join(unicodedata.normalize("NFKC", text).split())
    text = _HYPHEN_BREAK.sub("", text)
    removed = 0
    for rx in _HEADER_RES:
        text, n = rx.subn(" ", text)
        removed += n
    return " ".join(text.split()), removed


def chunk_words(words: list[str], window: int = WINDOW_WORDS,
                step: int = STEP_WORDS) -> list[list[str]]:
    chunks, i = [], 0
    while True:
        chunks.append(words[i:i + window])
        if i + window >= len(words):
            break
        i += step
    return chunks


def build_chunks(pages: list[dict]) -> tuple[list[dict], dict]:
    """Chunks (with source id, file, PDF page) and counters for checking."""
    chunks = []
    stats = {"headers_removed": 0, "pages_skipped": 0, "pages_used": 0,
             "reference_pages_dropped": 0, "reference_words_cut": 0,
             "cut_context": []}
    for rec in pages:
        sid, page = rec["source_id"], rec["pdf_page"]
        if page in SKIP_PAGES.get(sid, set()):
            stats["pages_skipped"] += 1
            continue
        ref_start = REFERENCES_START.get(sid)
        if ref_start and page > ref_start:
            stats["reference_pages_dropped"] += 1
            continue
        text, removed = clean_text(rec["text"])
        stats["headers_removed"] += removed
        if ref_start and page == ref_start:
            idx = text.find("References")
            if idx != -1:
                stats["reference_words_cut"] += len(text[idx:].split())
                stats["cut_context"].append(
                    f"page {page}: ...{' '.join(text[:idx].split()[-12:])} || "
                    f"{' '.join(text[idx:].split()[:8])}...")
                text = text[:idx]
        words = text.split()
        if len(words) < MIN_PAGE_WORDS:
            stats["pages_skipped"] += 1
            continue
        stats["pages_used"] += 1
        for k, part in enumerate(chunk_words(words)):
            chunks.append({
                "chunk_id": f"{sid}_p{page:02d}_c{k}",
                "source_id": sid,
                "file": rec["file"],
                "pdf_page": page,
                "text": " ".join(part),
                "n_words": len(part),
            })
    return chunks, stats
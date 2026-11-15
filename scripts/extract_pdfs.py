"""Phase 8, step 3: extract page text from the knowledge-base PDFs and check it.

Run from the project root with the virtual environment active:
    python scripts\\extract_pdfs.py
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.data.paths import DATA_PROCESSED, PROJECT_ROOT
from src.rag.pdf_extract import extract_pages, save_pages
from src.rag.sources import SOURCES

OUT_DIR = DATA_PROCESSED / "rag"


def odd_char_fraction(text: str) -> float:
    """Share of characters that are not letters, digits, spaces or common punctuation."""
    if not text:
        return 0.0
    ok = re.compile(r"[A-Za-z0-9\s.,;:()\[\]%/+\-=<>'\"\u2013\u2014\u00b0\u00b1]")
    return sum(1 for c in text if not ok.match(c)) / len(text)


def main() -> int:
    for sid in SOURCES:
        t0 = time.perf_counter()
        pages = extract_pages(sid)
        out = OUT_DIR / f"pages_{sid}.jsonl"
        save_pages(pages, out)
        lens = np.array([len(p["text"]) for p in pages])
        empty = [p["pdf_page"] for p in pages if len(p["text"].strip()) < 50]
        odd = np.array([odd_char_fraction(p["text"]) for p in pages])
        print(f"\n=== {sid}: {SOURCES[sid]['file']} ===")
        print(f"pages {len(pages)}, total characters {int(lens.sum())}, "
              f"extracted in {time.perf_counter() - t0:.1f}s")
        print(f"characters per page: min {lens.min()}, median {int(np.median(lens))}, "
              f"max {lens.max()}")
        print(f"pages with < 50 characters: {empty if empty else 'none'}")
        print(f"share of unusual characters: median {np.median(odd):.3f}, "
              f"max {odd.max():.3f} (page {pages[int(odd.argmax())]['pdf_page']})")
        for p in (pages[0], pages[len(pages) // 2]):
            sample = " ".join(p["text"].split())[:350]
            print(f"--- PDF page {p['pdf_page']} sample ---\n{sample}")
        print(f"saved {out.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
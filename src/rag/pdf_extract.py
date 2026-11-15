"""Extract text from PDFs, page by page, with source metadata."""
from __future__ import annotations

import json
from pathlib import Path

from pypdf import PdfReader

from src.rag.sources import MANUALS_DIR, SOURCES


def extract_pages(source_id: str) -> list[dict]:
    """Return one record per PDF page: source id, 1-based PDF page, text."""
    meta = SOURCES[source_id]
    reader = PdfReader(MANUALS_DIR / meta["file"])
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append({"source_id": source_id, "file": meta["file"],
                      "pdf_page": i, "text": text})
    return pages


def save_pages(pages: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in pages:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_pages(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]
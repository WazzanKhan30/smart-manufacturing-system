"""Find which PDF pages contain a phrase (case-insensitive).

Run from the project root with the virtual environment active:
    python scripts\\find_phrase.py "refined grinding"
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.paths import DATA_PROCESSED
from src.rag.pdf_extract import load_pages
from src.rag.sources import SOURCES


def main() -> int:
    if len(sys.argv) < 2:
        print('Usage: python scripts\\find_phrase.py "your phrase"')
        return 1
    phrase = " ".join(sys.argv[1:]).lower()
    found = False
    for sid in SOURCES:
        pages = load_pages(DATA_PROCESSED / "rag" / f"pages_{sid}.jsonl")
        hits = [p["pdf_page"] for p in pages
                if phrase in " ".join(p["text"].split()).lower()]
        if hits:
            found = True
            print(f"{sid}: PDF pages {hits}")
    if not found:
        print(f'"{phrase}" not found in any of the three papers')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
"""Phase 8, step 4: clean and chunk the extracted pages, then inspect the result.

Run from the project root with the virtual environment active:
    python scripts\\build_chunks.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.data.paths import DATA_PROCESSED, PROJECT_ROOT
from src.rag.chunking import build_chunks
from src.rag.pdf_extract import load_pages
from src.rag.sources import SOURCES

RAG_DIR = DATA_PROCESSED / "rag"
OUT = RAG_DIR / "chunks.jsonl"
LIGATURES = re.compile("[\ufb00-\ufb06]")
LEFTOVER_HEADER = re.compile(r"FOR PEER REVIEW|\d+ of \d+")


def main() -> int:
    all_chunks = []
    for sid in SOURCES:
        pages = load_pages(RAG_DIR / f"pages_{sid}.jsonl")
        chunks, stats = build_chunks(pages)
        all_chunks.extend(chunks)
        words = np.array([c["n_words"] for c in chunks])
        print(f"\n=== {sid} ===")
        print(f"pages used {stats['pages_used']}, skipped {stats['pages_skipped']}, "
              f"reference pages dropped {stats['reference_pages_dropped']}, "
              f"headers removed {stats['headers_removed']}")
        print(f"reference words cut on the start page: {stats['reference_words_cut']}")
        for ctx in stats["cut_context"]:
            print(f"  cut point -> {ctx}")
        print(f"chunks {len(chunks)}; words per chunk: min {words.min()}, "
              f"median {int(np.median(words))}, max {words.max()}")
        print(f"ligature characters remaining: "
              f"{sum(len(LIGATURES.findall(c['text'])) for c in chunks)}")
        print(f"chunks still containing 'FOR PEER REVIEW' or 'N of N': "
              f"{sum(1 for c in chunks if LEFTOVER_HEADER.search(c['text']))}")
        print(f"chunks still containing the word 'References': "
              f"{sum(1 for c in chunks if 'References' in c['text'])}")

    with OUT.open("w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"\nTotal chunks: {len(all_chunks)} -> {OUT.relative_to(PROJECT_ROOT)}")

    rng = np.random.default_rng(7)
    print("\n=== Three random chunks (seed 7) ===")
    for i in rng.choice(len(all_chunks), size=3, replace=False):
        c = all_chunks[int(i)]
        print(f"[{c['chunk_id']}] ({c['n_words']} words)\n{c['text'][:500]}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
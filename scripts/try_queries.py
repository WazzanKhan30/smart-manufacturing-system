"""Phase 8, step 6: look at what retrieval returns for a few questions.

Run from the project root with the virtual environment active:
    python scripts\\try_queries.py
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag.retriever import Retriever

QUERIES = [
    "What happens to a bearing when lubrication is insufficient?",
    "How is an envelope spectrum used to detect bearing faults?",
    "What caused the contact fatigue spalling on the inner ring raceway?",
    "What is time synchronous averaging?",
    "How do I bake a chocolate cake?",
]


def main() -> int:
    r = Retriever()
    print(f"Loaded {len(r.chunks)} chunks\n")
    for q in QUERIES:
        t0 = time.perf_counter()
        res = r.search(q, k=3)
        ms = (time.perf_counter() - t0) * 1000
        print(f"Q: {q}   ({ms:.0f} ms)")
        for x in res:
            snippet = x["text"][:230]
            print(f"  {x['rank']}. score {x['score']:.3f} | {x['source_id']} "
                  f"PDF p.{x['pdf_page']} | {x['chunk_id']}\n     {snippet}...")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
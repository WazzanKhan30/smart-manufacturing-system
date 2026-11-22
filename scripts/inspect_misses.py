"""Phase 8: print the top-5 retrieved chunks for the problem questions.

Run from the project root with the virtual environment active:
    python scripts\\inspect_misses.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.data.paths import PROJECT_ROOT
from src.rag.retriever import Retriever

IDS = ["q05", "q06", "q10"]


def main() -> int:
    tests = pd.read_csv(PROJECT_ROOT / "docs" / "rag_test_set.csv",
                        dtype=str, keep_default_na=False).set_index("id")
    r = Retriever()
    for qid in IDS:
        q = tests.loc[qid, "question"]
        print(f"\n=== {qid}: {q}")
        print(f"expected: {tests.loc[qid, 'expected_source']} "
              f"pages {tests.loc[qid, 'expected_pdf_pages']}")
        for x in r.search(q, k=5):
            print(f"  {x['rank']}. {x['score']:.3f} {x['source_id']} "
                  f"PDF p.{x['pdf_page']} ({x['chunk_id']})")
            print(f"     {x['text'][:260]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
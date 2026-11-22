"""Phase 8, step 7: score retrieval against the hand-checked test set.

Run from the project root with the virtual environment active:
    python scripts\\eval_retrieval.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.data.paths import PROJECT_ROOT
from src.rag.retriever import Retriever

TEST_CSV = PROJECT_ROOT / "docs" / "rag_test_set.csv"
OUT_CSV = PROJECT_ROOT / "docs" / "results" / "phase8_retrieval_eval.csv"
K = 5


def is_hit(result: dict, source: str, pages: set[int]) -> bool:
    return result["source_id"] == source and result["pdf_page"] in pages


def main() -> int:
    tests = pd.read_csv(TEST_CSV, dtype=str, keep_default_na=False)
    print(f"Test questions: {len(tests)} "
          f"({(tests['answerable'] == 'yes').sum()} answerable, "
          f"{(tests['answerable'] == 'no').sum()} not answerable)")
    r = Retriever()

    rows = []
    for _, t in tests.iterrows():
        res = r.search(t["question"], k=K)
        row = {"id": t["id"], "answerable": t["answerable"],
               "question": t["question"], "top1_score": res[0]["score"],
               "top1": f"{res[0]['source_id']} p.{res[0]['pdf_page']}"}
        if t["answerable"] == "yes":
            pages = {int(p) for p in t["expected_pdf_pages"].split(";") if p}
            hits = [is_hit(x, t["expected_source"], pages) for x in res]
            row["first_hit_rank"] = hits.index(True) + 1 if any(hits) else None
            row["score_of_first_hit"] = (res[hits.index(True)]["score"]
                                         if any(hits) else None)
        rows.append(row)
    df = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    ans = df[df["answerable"] == "yes"]
    ranks = ans["first_hit_rank"]
    print(f"\n=== Answerable questions ({len(ans)}) ===")
    for k in (1, 3, 5):
        n = int((ranks <= k).sum())
        print(f"Expected page found in top {k}: {n}/{len(ans)}")
    rr = [1 / x if pd.notna(x) else 0 for x in ranks]
    print(f"Mean reciprocal rank: {np.mean(rr):.3f}")
    print("\nPer question:")
    print(ans[["id", "first_hit_rank", "top1_score", "top1"]]
          .to_string(index=False))

    no = df[df["answerable"] == "no"]
    print(f"\n=== Not-answerable questions ({len(no)}): top-1 score ===")
    print(no[["id", "top1_score", "top1", "question"]].to_string(index=False))

    print("\n=== Score ranges (top-1 score) ===")
    print(f"answerable   : min {ans['top1_score'].min():.3f}, "
          f"max {ans['top1_score'].max():.3f}")
    print(f"unanswerable : min {no['top1_score'].min():.3f}, "
          f"max {no['top1_score'].max():.3f}")
    gap = ans["top1_score"].min() - no["top1_score"].max()
    print("A cutoff between the two ranges separates them on this test set."
          if gap > 0 else
          "The ranges OVERLAP: no single score cutoff separates them here.")
    print(f"\nSaved {OUT_CSV.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
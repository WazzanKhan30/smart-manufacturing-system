"""Phase 8, step 9: run the evidence-only answerer on every test question.

Run from the project root with the virtual environment active:
    python scripts\\try_answers.py
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.data.paths import PROJECT_ROOT
from src.rag.answer import EvidenceAnswerer


def main() -> int:
    tests = pd.read_csv(PROJECT_ROOT / "docs" / "rag_test_set.csv",
                        dtype=str, keep_default_na=False)
    ans = EvidenceAnswerer()
    times, counts = [], {}
    for _, t in tests.iterrows():
        t0 = time.perf_counter()
        out = ans.answer(t["question"])
        times.append((time.perf_counter() - t0) * 1000)
        counts[(t["answerable"], out["status"])] = counts.get(
            (t["answerable"], out["status"]), 0) + 1
        print(f"\n{t['id']} [{t['answerable']}] {out['status']} "
              f"(top chunk {out['top_chunk_score']:.3f}) {t['question']}")
        if out["unknown_terms"]:
            print(f"   unknown terms: {out['unknown_terms']}")
        for e in out["evidence"][:2]:
            print(f"   [{e['source_id']} PDF p.{e['pdf_page']}, "
                  f"{e['sentence_score']:.2f}] {e['sentence'][:200]}")
        if t["answerable"] == "no":
            for w in out["warnings"]:
                print(f"   warning: {w}")
    print("\n=== Status by question type ===")
    for (kind, status), n in sorted(counts.items()):
        print(f"answerable={kind:<4} status={status:<17} {n}")
    print(f"\nTime per question: median {np.median(times):.0f} ms, "
          f"p95 {np.percentile(times, 95):.0f} ms (single laptop, no language model)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
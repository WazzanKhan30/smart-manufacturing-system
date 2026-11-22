"""Phase 8: which content words of each test question appear nowhere in the corpus?

Run from the project root with the virtual environment active:
    python scripts\\check_unknown_terms.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.data.paths import PROJECT_ROOT
from src.rag.index import load_chunks

STOPWORDS = set("""
a an and are as at be been by can do does did for from how i in is it its of on or
that the their there this to was were what when where which who why will with
about after before into than then these those they you your
""".split())
TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokens(text: str) -> set[str]:
    """Lowercase words; hyphenated words also contribute their parts."""
    out = set()
    for t in TOKEN.findall(text.lower()):
        out.add(t)
        out.update(t.split("-"))
    return out


def main() -> int:
    vocab = set()
    for c in load_chunks():
        vocab |= tokens(c["text"])
    print(f"Corpus vocabulary: {len(vocab)} distinct words")

    tests = pd.read_csv(PROJECT_ROOT / "docs" / "rag_test_set.csv",
                        dtype=str, keep_default_na=False)
    print(f"\n{'id':<4}{'answerable':<11}unknown content words in the question")
    for _, t in tests.iterrows():
        words = [w for w in TOKEN.findall(t["question"].lower())
                 if w not in STOPWORDS and len(w) >= 3]
        unknown = [w for w in words if w not in vocab]
        print(f"{t['id']:<4}{t['answerable']:<11}{unknown if unknown else '-'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
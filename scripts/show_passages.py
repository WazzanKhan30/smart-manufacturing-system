"""Phase 8: show whole evidence passages with the best sentence marked.

Run from the project root with the virtual environment active:
    python scripts\\show_passages.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag.answer import EvidenceAnswerer

QUESTIONS = [
    "What happens to a bearing when lubrication is insufficient?",
    "What was the root cause of the governor bearing failure?",
    "What is the rated life of a 6205 deep-groove ball bearing?",
    "How often should a governor bearing be inspected?",
]


def main() -> int:
    ans = EvidenceAnswerer()
    for q in QUESTIONS:
        out = ans.answer(q)
        print(f"\n{'=' * 78}\nQ: {q}\nstatus: {out['status']}")
        for w in out["warnings"]:
            print(f"warning: {w}")
        for e in out["evidence"][:2]:
            marked = e["passage"].replace(e["sentence"], f">>> {e['sentence']} <<<")
            print(f"\n[{e['source_id']}, PDF page {e['pdf_page']}, licence {e['licence']}]")
            print(marked)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
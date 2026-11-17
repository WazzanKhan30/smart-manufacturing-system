"""Phase 8, step 6: embed all chunks, build and save the FAISS index, verify it.

Run from the project root with the virtual environment active:
    python scripts\\build_index.py
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sentence_transformers import SentenceTransformer

from src.data.paths import PROJECT_ROOT
from src.rag.index import (INDEX_PATH, META_PATH, MODEL_NAME, build_index,
                           load_chunks, save_index)


def main() -> int:
    chunks = load_chunks()
    print(f"Chunks: {len(chunks)}")
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    t0 = time.perf_counter()
    emb = model.encode([c["text"] for c in chunks], batch_size=32,
                       normalize_embeddings=True, show_progress_bar=False)
    print(f"Embedded in {time.perf_counter() - t0:.1f}s, shape {emb.shape}")

    index = build_index(emb)
    save_index(index, [c["chunk_id"] for c in chunks])
    print(f"Index vectors: {index.ntotal}; saved "
          f"{INDEX_PATH.relative_to(PROJECT_ROOT)} "
          f"({INDEX_PATH.stat().st_size / 1024:.0f} KB) and "
          f"{META_PATH.relative_to(PROJECT_ROOT)}")

    scores, ids = index.search(np.ascontiguousarray(emb, dtype="float32"), 1)
    self_hit = int((ids[:, 0] == np.arange(len(chunks))).sum())
    print(f"\nSelf-retrieval check: {self_hit}/{len(chunks)} chunks return themselves "
          f"as rank 1 (min score {scores.min():.3f})")
    return 0 if self_hit == len(chunks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
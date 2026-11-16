"""Phase 8, step 5: load the embedding model and check our chunking assumptions.

Run from the project root with the virtual environment active:
    python scripts\\check_embedder.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sentence_transformers import SentenceTransformer

from src.data.paths import DATA_PROCESSED
from src.rag.pdf_extract import load_pages  # noqa: F401  (kept for consistency)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNKS = DATA_PROCESSED / "rag" / "chunks.jsonl"


def main() -> int:
    import json

    t0 = time.perf_counter()
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    print(f"Model loaded in {time.perf_counter() - t0:.1f}s")
    print(f"max_seq_length: {model.max_seq_length}")
    print(f"embedding dimension: {model.get_embedding_dimension()}")

    with CHUNKS.open(encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]
    texts = [c["text"] for c in chunks]

    ids = model.tokenizer(texts, truncation=False, add_special_tokens=True)["input_ids"]
    lens = np.array([len(x) for x in ids])
    print(f"\nTokens per chunk over {len(chunks)} chunks: min {lens.min()}, "
          f"median {int(np.median(lens))}, p95 {int(np.percentile(lens, 95))}, "
          f"max {lens.max()}")
    over = int((lens > model.max_seq_length).sum())
    print(f"Chunks longer than the model limit ({model.max_seq_length}): {over}")

    t0 = time.perf_counter()
    emb = model.encode(texts, batch_size=32, normalize_embeddings=True,
                       show_progress_bar=False)
    secs = time.perf_counter() - t0
    print(f"\nEncoded {len(texts)} chunks in {secs:.1f}s "
          f"({secs / len(texts) * 1000:.0f} ms per chunk), shape {emb.shape}")
    print(f"Embedding norms (should be ~1.0): min {np.linalg.norm(emb, axis=1).min():.3f}, "
          f"max {np.linalg.norm(emb, axis=1).max():.3f}")

    q = model.encode(
        ["bearing outer race fault vibration",
         "damage on the outer ring raceway of a bearing",
         "recipe for chocolate cake"],
        normalize_embeddings=True,
    )
    print("\nSanity check (cosine similarity):")
    print(f"  related pair   : {float(q[0] @ q[1]):.3f}")
    print(f"  unrelated pair : {float(q[0] @ q[2]):.3f}")

    t0 = time.perf_counter()
    for _ in range(20):
        model.encode(["what causes bearing overheating"], normalize_embeddings=True)
    print(f"\nSingle-query encoding: {(time.perf_counter() - t0) / 20 * 1000:.0f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
"""FAISS index for the RAG chunks: build, save, load."""
from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np

from src.data.paths import DATA_PROCESSED

RAG_DIR = DATA_PROCESSED / "rag"
CHUNKS_PATH = RAG_DIR / "chunks.jsonl"
INDEX_PATH = RAG_DIR / "chunks.faiss"
META_PATH = RAG_DIR / "index_meta.json"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_chunks(path: Path = CHUNKS_PATH) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def build_index(embeddings: np.ndarray) -> faiss.Index:
    """Exact inner-product index; embeddings must be L2-normalised."""
    emb = np.ascontiguousarray(embeddings, dtype="float32")
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    return index


def save_index(index: faiss.Index, chunk_ids: list[str], model_name: str = MODEL_NAME) -> None:
    RAG_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_PATH))
    META_PATH.write_text(json.dumps({
        "model": model_name,
        "n_vectors": int(index.ntotal),
        "dim": int(index.d),
        "chunk_ids": chunk_ids,
    }, indent=1), encoding="utf-8")
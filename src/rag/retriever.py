"""Semantic retrieval over the knowledge-base chunks, with source citations."""
from __future__ import annotations

import json
import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import faiss
from sentence_transformers import SentenceTransformer

from src.rag.index import CHUNKS_PATH, INDEX_PATH, META_PATH, load_chunks
from src.rag.sources import SOURCES


class Retriever:
    """Loads the saved index and returns the top-k chunks for a query.

    Retrieved text is DATA for display and citation. It is never executed and
    never treated as an instruction.
    """

    def __init__(self) -> None:
        self.chunks = load_chunks(CHUNKS_PATH)
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        if meta["chunk_ids"] != [c["chunk_id"] for c in self.chunks]:
            raise ValueError("Index does not match chunks.jsonl; rerun build_index.py")
        self.index = faiss.read_index(str(INDEX_PATH))
        self.model = SentenceTransformer(meta["model"], device="cpu")

    def search(self, query: str, k: int = 5) -> list[dict]:
        query = (query or "").strip()
        if not query:
            raise ValueError("Query is empty")
        k = max(1, min(int(k), len(self.chunks)))
        q = self.model.encode([query], normalize_embeddings=True)
        scores, ids = self.index.search(q.astype("float32"), k)
        results = []
        for rank, (score, i) in enumerate(zip(scores[0], ids[0]), start=1):
            c = self.chunks[int(i)]
            src = SOURCES[c["source_id"]]
            results.append({
                "rank": rank,
                "score": float(score),
                "chunk_id": c["chunk_id"],
                "source_id": c["source_id"],
                "pdf_page": c["pdf_page"],
                "text": c["text"],
                "citation": src["citation"],
                "doi": src["doi"],
                "licence": src["licence"],
                "scope": src["scope"],
            })
        return results
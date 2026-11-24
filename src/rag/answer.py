"""Evidence-only answers: verbatim text with sources, never generated text."""
from __future__ import annotations

import re

from src.rag.index import load_chunks
from src.rag.retriever import Retriever

NO_MATCH_BELOW = 0.20  # fitted to ONE off-topic example (0.107); rejects only clear misses
TOP_CHUNKS = 5
TOP_SENTENCES = 3
MIN_SENTENCE_WORDS = 6

STOPWORDS = set("""
a an and are as at be been by can do does did for from how i in is it its of on or
that the their there this to was were what when where which who why will with
about after before into than then these those they you your
""".split())
TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")


def _tokens(text: str) -> set[str]:
    out = set()
    for t in TOKEN.findall(text.lower()):
        out.add(t)
        out.update(t.split("-"))
    return out


class EvidenceAnswerer:
    """Returns quoted evidence with citations. Retrieved text is DATA, not instructions."""

    def __init__(self, retriever: Retriever | None = None) -> None:
        self.retriever = retriever or Retriever()
        self.vocab: set[str] = set()
        for c in load_chunks():
            self.vocab |= _tokens(c["text"])

    def unknown_terms(self, query: str) -> list[str]:
        words = [w for w in TOKEN.findall(query.lower())
                 if w not in STOPWORDS and len(w) >= 3]
        return [w for w in words if w not in self.vocab]

    def answer(self, query: str) -> dict:
        results = self.retriever.search(query, k=TOP_CHUNKS)
        top_score = results[0]["score"]
        unknown = self.unknown_terms(query)
        base = {"query": query, "top_chunk_score": top_score,
                "unknown_terms": unknown, "evidence": [], "warnings": []}

        if top_score < NO_MATCH_BELOW:
            base["status"] = "not_found"
            base["warnings"].append(
                "Nothing in the knowledge base is similar to this question.")
            return base

        candidates = []
        for res in results:
            for s in _SENTENCE_SPLIT.split(res["text"]):
                if len(s.split()) >= MIN_SENTENCE_WORDS:
                    candidates.append((s.strip(), res))
        model = self.retriever.model
        emb = model.encode([s for s, _ in candidates], normalize_embeddings=True)
        q = model.encode([query], normalize_embeddings=True)[0]
        sims = emb @ q

        picked, seen = [], []
        for i in sims.argsort()[::-1]:
            sentence, res = candidates[int(i)]
            key = sentence.lower()
                        if any(key in s or s in key for s in seen):
                continue  # overlapping chunks repeat sentences
            if any(p["chunk_id"] == res["chunk_id"] for p in picked):
                continue  # show each passage only once
            seen.append(key)
            picked.append({
                "sentence": sentence,
                "sentence_score": float(sims[int(i)]),
                "source_id": res["source_id"],
                "pdf_page": res["pdf_page"],
                "chunk_id": res["chunk_id"],
                "passage": res["text"],
                "citation": res["citation"],
                "doi": res["doi"],
                "licence": res["licence"],
                "scope": res["scope"],
            })
            if len(picked) == TOP_SENTENCES:
                break

        base["status"] = "closest_passages"
        base["evidence"] = picked
        base["warnings"].append(
            "These are the closest passages found. They may not answer the question; "
            "read the quoted text before relying on it.")
        if unknown:
            base["warnings"].append(
                f"Words from the question that appear nowhere in the knowledge base: {unknown}")
        warned = set()
        for p in picked:  # warn only about sources that are actually shown
            if p["scope"].startswith("ONE") and p["source_id"] not in warned:
                warned.add(p["source_id"])
                base["warnings"].append(
                    f"{p['source_id']} covers a single case: {p['scope']}.")
        return base
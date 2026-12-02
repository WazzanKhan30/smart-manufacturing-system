"""Typed adapter for the evidence-only RAG answerer."""
from __future__ import annotations

from src.agents.contracts import EvidenceOutput
from src.rag.answer import EvidenceAnswerer


def retrieve_evidence(query: str, answerer: EvidenceAnswerer) -> EvidenceOutput:
    return EvidenceOutput.model_validate(answerer.answer(query))

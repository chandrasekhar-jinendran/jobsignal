"""Retrieve → answer. The single seam between the store and the LLM."""

from __future__ import annotations

from .store import Hit


class RagPipeline:
    def __init__(self, store, llm, top_k: int):
        self._store = store
        self._llm = llm
        self._top_k = top_k

    def ask(self, question: str) -> dict:
        hits: list[Hit] = self._store.query(question, self._top_k)
        answer = self._llm.answer(question, hits)
        return {
            "answer": answer,
            "mode": self._llm.mode,
            "sources": [
                {
                    "posting_id": h.metadata.get("posting_id"),
                    "title": h.metadata.get("title"),
                    "company": h.metadata.get("company", ""),
                    "snippet": h.text[:200],
                    "score": h.score,
                }
                for h in hits
            ],
        }

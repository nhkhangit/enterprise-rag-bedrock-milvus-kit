"""Feedback scoring and citation hit-rate evaluator for live RAG quality."""

from __future__ import annotations

from collections.abc import Sequence

from enterprise_rag.domain.models import FeedbackEntry


class FeedbackEvaluator:
    def __init__(self) -> None:
        self._entries: list[FeedbackEntry] = []

    def record(self, entry: FeedbackEntry) -> None:
        if not 1 <= entry.rating <= 5:
            raise ValueError("rating must be between 1 and 5")
        self._entries.append(entry)

    def summary(self) -> dict[str, float]:
        if not self._entries:
            return {"count": 0.0, "avg_rating": 0.0, "citation_hit_rate": 0.0}
        count = len(self._entries)
        avg_rating = sum(e.rating for e in self._entries) / count
        hit_rate = sum(1 for e in self._entries if e.citation_hit) / count
        return {
            "count": float(count),
            "avg_rating": round(avg_rating, 3),
            "citation_hit_rate": round(hit_rate, 3),
        }

    @staticmethod
    def expected_doc_hit(citations: Sequence[str], expected_doc_id: str) -> bool:
        return any(c.startswith(f"{expected_doc_id}#") for c in citations)

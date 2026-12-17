"""Reranker abstraction mirroring Cohere Rerank semantic boost."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from enterprise_rag.domain.models import ScoredPassage
from enterprise_rag.retrieval.hybrid_retriever import tokenize


class Reranker(Protocol):
    def rerank(
        self, query: str, passages: Sequence[ScoredPassage], top_n: int = 3
    ) -> list[ScoredPassage]: ...


class LexicalCoverageReranker:
    """Deterministic offline reranker scoring query-term coverage + prior retrieval rank."""

    def rerank(
        self, query: str, passages: Sequence[ScoredPassage], top_n: int = 3
    ) -> list[ScoredPassage]:
        q_tokens = tokenize(query)
        if not q_tokens:
            return list(passages)[:top_n]

        reranked: list[ScoredPassage] = []
        for p in passages:
            c_tokens = tokenize(p.chunk.text)
            coverage = len(q_tokens & c_tokens) / len(q_tokens)
            combined = round(0.7 * coverage + 0.3 * min(1.0, p.score * 20.0), 6)
            reranked.append(
                ScoredPassage(
                    chunk=p.chunk,
                    score=combined,
                    retrieval_channel="reranked",
                )
            )
        reranked.sort(key=lambda item: item.score, reverse=True)
        return reranked[:top_n]

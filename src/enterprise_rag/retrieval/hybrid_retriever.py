"""ACL-filtered Hybrid Retriever combining dense cosine similarity and lexical RRF."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Sequence

from enterprise_rag.domain.models import DocumentChunk, ScoredPassage


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


class HybridAclRetriever:
    """Performs Milvus-style scalar ACL filtering before fusing dense and lexical rankings."""

    def __init__(self, chunks: Sequence[DocumentChunk], rrf_k: int = 60) -> None:
        self._chunks = list(chunks)
        self._rrf_k = rrf_k

    def search(
        self,
        query_text: str,
        query_embedding: Sequence[float],
        allowed_departments: set[str],
        top_k: int = 5,
    ) -> list[ScoredPassage]:
        scoped = [c for c in self._chunks if c.department_acl in allowed_departments]
        if not scoped:
            return []

        dense_ranked = sorted(
            scoped,
            key=lambda c: cosine_similarity(query_embedding, c.embedding),
            reverse=True,
        )
        q_tokens = tokenize(query_text)
        lexical_ranked = sorted(
            scoped,
            key=lambda c: len(q_tokens & tokenize(c.text)),
            reverse=True,
        )

        rrf_scores: dict[str, float] = defaultdict(float)
        by_id: dict[str, DocumentChunk] = {c.chunk_id: c for c in scoped}

        for rank, chunk in enumerate(dense_ranked, start=1):
            rrf_scores[chunk.chunk_id] += 1.0 / (self._rrf_k + rank)
        for rank, chunk in enumerate(lexical_ranked, start=1):
            rrf_scores[chunk.chunk_id] += 1.0 / (self._rrf_k + rank)

        ordered = sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [
            ScoredPassage(chunk=by_id[cid], score=round(score, 6), retrieval_channel="hybrid_rrf")
            for cid, score in ordered
        ]

"""Domain models for ACL-aware hybrid retrieval, reranking, and feedback evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    doc_id: str
    department_acl: str
    source_type: str
    text: str
    embedding: tuple[float, ...]


@dataclass(frozen=True)
class ScoredPassage:
    chunk: DocumentChunk
    score: float
    retrieval_channel: str


@dataclass(frozen=True)
class RagAnswer:
    query: str
    model_id: str
    answer: str
    citations: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class FeedbackEntry:
    query: str
    model_id: str
    rating: int
    citation_hit: bool

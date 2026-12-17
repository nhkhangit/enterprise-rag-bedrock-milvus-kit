"""Unit tests for ACL-scoped hybrid retrieval, reranking, Bedrock routing, and feedback."""

from __future__ import annotations

import unittest

from enterprise_rag.domain.models import DocumentChunk, FeedbackEntry
from enterprise_rag.evaluation.feedback import FeedbackEvaluator
from enterprise_rag.llm.bedrock_gateway import BedrockModelRouter
from enterprise_rag.rerank.reranker import LexicalCoverageReranker
from enterprise_rag.retrieval.hybrid_retriever import HybridAclRetriever


class TestEnterpriseRagKit(unittest.TestCase):
    def setUp(self) -> None:
        self.chunks = [
            DocumentChunk(
                chunk_id="c1",
                doc_id="policy-api-01",
                department_acl="engineering",
                source_type="PDF",
                text="Idempotency keys prevent duplicate Kafka payment events during retries.",
                embedding=(0.9, 0.1, 0.0),
            ),
            DocumentChunk(
                chunk_id="c2",
                doc_id="restricted-hr-09",
                department_acl="hr-confidential",
                source_type="DOCX",
                text="Confidential compensation review policy with Kafka keyword.",
                embedding=(0.95, 0.05, 0.0),
            ),
            DocumentChunk(
                chunk_id="c3",
                doc_id="ops-runbook-02",
                department_acl="engineering",
                source_type="XLSX",
                text="Kubernetes Calico NetworkPolicy denies default cross-namespace traffic.",
                embedding=(0.1, 0.9, 0.0),
            ),
        ]

    def test_acl_blocks_unauthorized_department_and_reranks(self) -> None:
        retriever = HybridAclRetriever(self.chunks)
        passages = retriever.search(
            query_text="Kafka idempotency retries",
            query_embedding=(0.92, 0.08, 0.0),
            allowed_departments={"engineering"},
            top_k=2,
        )
        doc_ids = [p.chunk.doc_id for p in passages]
        self.assertNotIn("restricted-hr-09", doc_ids)
        self.assertEqual(doc_ids[0], "policy-api-01")

        reranked = LexicalCoverageReranker().rerank("Kafka idempotency retries", passages, top_n=1)
        self.assertEqual(reranked[0].chunk.doc_id, "policy-api-01")
        self.assertEqual(reranked[0].retrieval_channel, "reranked")

    def test_bedrock_routing_and_feedback_evaluator(self) -> None:
        router = BedrockModelRouter()
        retriever = HybridAclRetriever(self.chunks)
        passages = retriever.search(
            "Calico NetworkPolicy",
            (0.1, 0.9, 0.0),
            allowed_departments={"engineering"},
            top_k=1,
        )
        answer = router.synthesize_grounded("Calico NetworkPolicy", passages, mode="reasoning")
        self.assertIn("claude", answer.model_id)
        self.assertTrue(FeedbackEvaluator.expected_doc_hit(answer.citations, "ops-runbook-02"))

        ev = FeedbackEvaluator()
        ev.record(FeedbackEntry(query="q1", model_id=answer.model_id, rating=5, citation_hit=True))
        ev.record(FeedbackEntry(query="q2", model_id=answer.model_id, rating=4, citation_hit=False))
        summary = ev.summary()
        self.assertEqual(summary["count"], 2.0)
        self.assertEqual(summary["avg_rating"], 4.5)
        self.assertEqual(summary["citation_hit_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()

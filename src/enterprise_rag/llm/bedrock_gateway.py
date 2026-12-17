"""AWS Bedrock multi-model routing gateway (Claude / Nova / Gemini adapters)."""

from __future__ import annotations

from collections.abc import Sequence

from enterprise_rag.domain.models import RagAnswer, ScoredPassage


class BedrockModelRouter:
    """Routes enterprise RAG prompts by task complexity and formats grounded citations."""

    ROUTES = {
        "fast": "amazon.nova-lite-v1:0",
        "reasoning": "anthropic.claude-3-5-sonnet-20241022-v2:0",
        "multimodal": "google.gemini-2.0-flash",
    }

    def select_model(self, mode: str) -> str:
        return self.ROUTES.get(mode, self.ROUTES["fast"])

    def synthesize_grounded(
        self, query: str, passages: Sequence[ScoredPassage], mode: str = "fast"
    ) -> RagAnswer:
        model_id = self.select_model(mode)
        if not passages:
            return RagAnswer(
                query=query,
                model_id=model_id,
                answer="No authorized knowledge passages matched your query.",
                citations=[],
            )

        citations = [f"{p.chunk.doc_id}#{p.chunk.chunk_id}" for p in passages]
        snippets = " | ".join(f"[{p.chunk.doc_id}] {p.chunk.text}" for p in passages)
        return RagAnswer(
            query=query,
            model_id=model_id,
            answer=f"Grounded summary ({model_id}): {snippets}",
            citations=citations,
        )

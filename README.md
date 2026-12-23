# Enterprise Hybrid RAG Kit (AWS Bedrock + Milvus ACL)

[![Enterprise RAG CI](https://github.com/nhkhangit/enterprise-rag-bedrock-milvus-kit/actions/workflows/rag-ci.yml/badge.svg)](https://github.com/nhkhangit/enterprise-rag-bedrock-milvus-kit/actions/workflows/rag-ci.yml)

A clean reference kit for **Enterprise Retrieval-Augmented Generation (RAG)**: scalar ACL isolation on **Milvus**, hybrid dense + lexical Reciprocal Rank Fusion (RRF), reranking (**Cohere** pattern), multi-model **AWS Bedrock** routing, and user feedback evaluation.

---

## Enterprise RAG & ACL Architecture

```mermaid
flowchart LR
    User["Employee Query + Dept ACL"] --> Retriever["HybridAclRetriever\n(Milvus Scalar ACL Filter + RRF)"]
    Milvus[("Milvus HNSW\nPDF · DOCX · XLSX")] --> Retriever
    Retriever --> Reranker["Reranker\n(Cohere Pattern)"]
    Reranker --> Router["BedrockModelRouter\n(Claude · Nova · Gemini)"]
    Router --> Eval["FeedbackEvaluator\n(Rating + Citation Hit Rate)"]
```

## Key Capabilities

- **Zero-Leak ACL Isolation:** Filters by `department_acl` *before* vector/lexical fusion ([`milvus_collection.json`](./schemas/milvus_collection.json)).
- **Hybrid RRF + Reranking:** Combines semantic similarity with exact lexical term hits, followed by top-N reranking.
- **Multi-Model Gateway & Eval Loop:** Routes by latency/reasoning mode and tracks citation hit rates alongside user feedback scores.

For a comparison using the same retrieval stages, see the [PostgreSQL and pgvector hybrid search walkthrough (Vietnamese)](https://sa.geometal.store/lessons/hybrid-search-rag-postgresql-pgvector-hnsw-bm25-reranking). Follow one query through the access filter, rank fusion and reranker. Where would you measure how many permitted results survived?

## Quick Verification

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

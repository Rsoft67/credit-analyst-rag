Evaluated on 40 questions over 10 documents (25001 chunks), embedder `intfloat/multilingual-e5-small`, default reranker `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`.

| Retrieval | Rerank | Chunk size | Hit@1 | Hit@5 | Hit@10 | MRR@10 | p50 latency |
|---|---|---|---|---|---|---|---|
| bm25 | no | 1200 | 0.49 | 0.80 | 0.91 | 0.62 | 5 ms |
| dense | no | 1200 | 0.40 | 0.74 | 0.83 | 0.56 | 12 ms |
| hybrid | no | 1200 | 0.49 | 0.83 | 0.89 | 0.64 | 19 ms |
| hybrid | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | 1200 | 0.66 | 0.89 | 0.91 | 0.74 | 2468 ms |
| hybrid | `BAAI/bge-reranker-base` | 1200 | 0.71 | 0.94 | 0.94 | 0.80 | 7525 ms |

| Reranker | Unanswerable refused | by company name | by low score | Answerable wrongly refused |
|---|---|---|---|---|
| `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (1200) | 2/5 | 2 | 0 | 0/35 |
| `BAAI/bge-reranker-base` (1200) | 3/5 | 2 | 1 | 0/35 |

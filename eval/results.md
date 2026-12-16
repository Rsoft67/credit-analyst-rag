Evaluated on 40 questions over 10 documents (25001 chunks), embedder `intfloat/multilingual-e5-small`, reranker `BAAI/bge-reranker-v2-m3`.

| Retrieval | Rerank | Chunk size | Hit@1 | Hit@5 | Hit@10 | MRR@10 | p50 latency |
|---|---|---|---|---|---|---|---|
| bm25 | no | 1200 | 0.49 | 0.80 | 0.89 | 0.62 | 6 ms |
| dense | no | 1200 | 0.37 | 0.71 | 0.80 | 0.53 | 13 ms |
| hybrid | no | 1200 | 0.49 | 0.80 | 0.86 | 0.63 | 28 ms |
| hybrid | yes | 1200 | 0.66 | 0.91 | 0.91 | 0.76 | 25337 ms |

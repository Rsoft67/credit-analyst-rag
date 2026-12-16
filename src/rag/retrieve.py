"""Hybrid retrieval: BM25 + dense search fused with Reciprocal Rank Fusion, then
optional cross-encoder reranking.

Access control is applied *before* ranking: a user never receives, and the LLM never
sees, a chunk from a document outside the user's groups.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .bm25 import tokenize
from .index import Index
from .models import CrossEncoderReranker, Embedder

MODES = ("bm25", "dense", "hybrid")


@dataclass
class Hit:
    idx: int
    score: float                 # final score used for ordering
    rerank_score: float | None = None
    ranks: dict = field(default_factory=dict)   # rank in each retriever (debug / eval)


@dataclass
class Filters:
    company: str | None = None
    year: int | None = None
    groups: list[str] | None = None   # None = no access restriction (admin / offline eval)


class Retriever:
    def __init__(self, index: Index, embedder: Embedder | None, reranker: CrossEncoderReranker | None = None,
                 candidates: int = 50, rrf_k: int = 60):
        self.index = index
        self.embedder = embedder
        self.reranker = reranker
        self.candidates = candidates
        self.rrf_k = rrf_k

    def _mask(self, f: Filters) -> np.ndarray:
        m = np.ones(len(self.index.chunks), dtype=bool)
        if f.company or f.year or f.groups is not None:
            want_company = f.company.lower() if f.company else None
            allowed = set(f.groups) if f.groups is not None else None
            for i, c in enumerate(self.index.chunks):
                wrong_company = want_company and c.company.lower() != want_company
                wrong_year = f.year and c.year != f.year
                forbidden = allowed is not None and not allowed.intersection(c.groups)
                if wrong_company or wrong_year or forbidden:
                    m[i] = False
        return m

    def _top(self, scores: np.ndarray, mask: np.ndarray, n: int) -> list[int]:
        s = np.where(mask, scores, -np.inf)
        n = min(n, int(mask.sum()))
        if n <= 0:
            return []
        top = np.argpartition(-s, n - 1)[:n]
        top = top[np.argsort(-s[top])]
        return [int(i) for i in top if np.isfinite(s[i]) and s[i] > 0]

    def search(self, query: str, k: int = 6, mode: str = "hybrid", filters: Filters | None = None,
               rerank: bool = True) -> list[Hit]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        f = filters or Filters()
        mask = self._mask(f)
        if not mask.any():
            return []

        lists: dict[str, list[int]] = {}
        if mode in ("bm25", "hybrid"):
            lists["bm25"] = self._top(self.index.bm25.scores(tokenize(query)), mask, self.candidates)
        if mode in ("dense", "hybrid"):
            if self.embedder is None or self.index.vectors.shape[1] == 0:
                raise RuntimeError("Dense search needs an embedder and an index built with vectors.")
            q = self.embedder.embed_query(query)
            # shift cosine to (0, 2] so that _top's "> 0" test keeps every masked chunk
            lists["dense"] = self._top(self.index.vectors @ q + 1.0001, mask, self.candidates)

        fused: dict[int, Hit] = {}
        for name, ids in lists.items():
            for rank, i in enumerate(ids):
                h = fused.setdefault(i, Hit(idx=i, score=0.0))
                h.score += 1.0 / (self.rrf_k + rank + 1)
                h.ranks[name] = rank + 1
        hits = sorted(fused.values(), key=lambda h: -h.score)

        if rerank and self.reranker is not None and hits:
            pool = hits[: max(k * 4, 20)]
            texts = [self.index.chunks[h.idx].header() + "\n" + self.index.chunks[h.idx].text for h in pool]
            for h, s in zip(pool, self.reranker.scores(query, texts), strict=True):
                h.rerank_score = float(s)
                h.score = float(s)
            hits = sorted(pool, key=lambda h: -h.score)
        return hits[:k]

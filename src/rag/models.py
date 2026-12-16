"""Embedding and reranking models behind small interfaces.

Heavy models (sentence-transformers) are imported lazily so that the API, the tests
and BM25-only runs do not need torch. `HashingEmbedder` is a dependency-free
stand-in used by the test suite and for offline smoke runs.
"""
from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np

from .bm25 import tokenize


class Embedder(Protocol):
    name: str
    dim: int

    def embed_passages(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, batch_size: int = 32):
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()
        self.batch_size = batch_size
        # E5 models are trained with these prefixes; others ignore them harmlessly.
        self._e5 = "e5" in model_name.lower()

    def _enc(self, texts: list[str]) -> np.ndarray:
        v = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                              show_progress_bar=len(texts) > 256, convert_to_numpy=True)
        return v.astype(np.float32)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._enc([f"passage: {t}" if self._e5 else t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._enc([f"query: {text}" if self._e5 else text])[0]


class HashingEmbedder:
    """Bag-of-words hashed into a fixed vector. Not semantic, but deterministic and fast."""

    def __init__(self, dim: int = 512):
        self.name = f"hashing-{dim}"
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for t in tokenize(text):
            h = int(hashlib.md5(t.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder

        self.name = model_name
        self.model = CrossEncoder(model_name, max_length=512)

    def scores(self, query: str, passages: list[str]) -> np.ndarray:
        if not passages:
            return np.zeros(0, dtype=np.float32)
        raw = np.asarray(self.model.predict([(query, p) for p in passages]), dtype=np.float32)
        # Some cross-encoders return logits, others probabilities: map both to 0-1.
        if raw.min() < 0 or raw.max() > 1:
            raw = 1 / (1 + np.exp(-raw))
        return raw


def load_embedder(name: str) -> Embedder:
    if name.startswith("hashing"):
        dim = int(name.split("-")[1]) if "-" in name else 512
        return HashingEmbedder(dim)
    return SentenceTransformerEmbedder(name)

"""Small BM25 (Okapi) implementation with a French-aware tokenizer.

Keyword search matters here: company names, accounting terms ("EBITDA", "covenant")
and exact figures are things dense embeddings tend to blur.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

import numpy as np

STOPWORDS = frozenset({
    "a", "au", "aux", "avec", "ce", "ces", "dans", "de", "des", "du", "elle", "en", "et", "eux", "il", "je",
    "la", "le", "les", "leur", "lui", "ma", "mais", "me", "meme", "mes", "moi", "mon", "ne", "nos", "notre",
    "nous", "on", "ou", "par", "pas", "pour", "qu", "que", "qui", "sa", "se", "ses", "son", "sur", "ta",
    "te", "tes", "toi", "ton", "tu", "un", "une", "vos", "votre", "vous", "c", "d", "j", "l", "m", "n", "s",
    "t", "y", "ete", "etre", "est", "sont", "ont", "ainsi", "cette", "cet", "ceux", "comme", "dont",
    "plus", "tres", "sans", "sous", "entre", "lors", "quel", "quelle", "quels", "quelles", "the", "of",
    "and", "to", "in", "for", "by", "with", "at", "from", "as", "is", "are", "was", "were", "be",
    "this", "that", "an", "or",
})

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)?")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def tokenize(text: str) -> list[str]:
    toks = TOKEN_RE.findall(normalize(text))
    out = []
    for t in toks:
        if t in STOPWORDS or len(t) == 1 and not t.isdigit():
            continue
        # crude plural stripping keeps "risques" == "risque" without a stemmer dependency
        if len(t) > 4 and t.endswith(("s", "x")) and not t[-2].isdigit():
            t = t[:-1]
        out.append(t)
    return out


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(docs)
        self.lengths = np.array([len(d) for d in docs], dtype=np.float32)
        self.avgdl = float(self.lengths.mean()) if self.n else 0.0
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for i, d in enumerate(docs):
            for term, tf in Counter(d).items():
                self.postings.setdefault(term, []).append((i, tf))
        self.idf = {t: math.log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}

    def scores(self, query_tokens: list[str]) -> np.ndarray:
        s = np.zeros(self.n, dtype=np.float32)
        if not self.n:
            return s
        norm = self.k1 * (1 - self.b + self.b * self.lengths / max(self.avgdl, 1e-9))
        for t in set(query_tokens):
            for i, tf in self.postings.get(t, ()):
                s[i] += self.idf[t] * tf * (self.k1 + 1) / (tf + norm[i])
        return s

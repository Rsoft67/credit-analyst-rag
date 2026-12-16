"""Glue between retrieval, generation and logging. Used by both the API and the CLI."""
from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import dataclass

from .companies import absent_company
from .config import Settings
from .generate import REFUSAL_TEXT, Answer, Generator
from .index import Index
from .models import CrossEncoderReranker, load_embedder
from .retrieve import Filters, Retriever


@dataclass
class User:
    name: str
    groups: list[str]


class RagService:
    def __init__(self, settings: Settings, index: Index | None = None, embedder=None, reranker=None,
                 generator: Generator | None = None):
        self.s = settings
        self.index = index or Index.load(settings.index_dir)
        if embedder is None:
            embedder = load_embedder(self.index.manifest["embedder"])
        if reranker is None and settings.use_reranker:
            reranker = CrossEncoderReranker(settings.reranker)
        self.retriever = Retriever(self.index, embedder, reranker, settings.candidates, settings.rrf_k)
        self.generator = generator or Generator(settings)
        self._lock = threading.Lock()
        settings.log_dir.mkdir(parents=True, exist_ok=True)

    def documents(self, user: User) -> list[dict]:
        allowed = set(user.groups)
        return [{"doc_id": d, **{k: v for k, v in m.items() if k not in ("sha256",)}}
                for d, m in self.index.manifest["docs"].items() if allowed.intersection(m["groups"])]

    def ask(self, question: str, user: User, company: str | None = None, year: int | None = None,
            mode: str = "hybrid") -> dict:
        qid = uuid.uuid4().hex[:12]
        t0 = time.time()
        # An explicit company filter already says where to look: no name check needed.
        absent = None if company else absent_company(
            question, {d["company"] for d in self.documents(user)},
            {m["company"] for m in self.index.manifest["docs"].values()})
        hits = [] if absent else self.retriever.search(
            question, k=self.s.top_k, mode=mode, filters=Filters(company=company, year=year, groups=user.groups))
        t_ret = time.time()
        chunks = [self.index.chunks[h.idx] for h in hits]
        best = hits[0].rerank_score if hits else None
        if absent:
            ans = Answer(REFUSAL_TEXT, True, [], reason="company_not_in_corpus")
        else:
            ans = self.generator.answer(question, chunks, best)
        t_end = time.time()

        sources = [{"n": i + 1, "doc_id": c.doc_id, "company": c.company, "year": c.year, "page": c.page,
                    "section": c.section, "kind": c.kind, "excerpt": c.text[:600],
                    "url": self.index.manifest["docs"].get(c.doc_id, {}).get("url", ""),
                    "cited": i in ans.citations}
                   for i, c in enumerate(chunks)]
        result = {
            "query_id": qid, "answer": ans.text, "refused": ans.refused, "reason": ans.reason,
            "sources": sources,
            "timings_ms": {"retrieval": int((t_ret - t0) * 1000), "generation": int((t_end - t_ret) * 1000),
                           "total": int((t_end - t0) * 1000)},
            "usage": ans.usage,
        }
        self._log("queries.jsonl", {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "query_id": qid, "user": user.name, "question": question,
            "company": company, "year": year, "mode": mode, "refused": ans.refused, "reason": ans.reason,
            "top_pages": [f"{c.doc_id}:p{c.page}" for c in chunks], "best_rerank": best,
            "timings_ms": result["timings_ms"], "usage": ans.usage})
        return result

    def feedback(self, query_id: str, user: User, rating: int, comment: str = "") -> None:
        self._log("feedback.jsonl", {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "query_id": query_id,
                                     "user": user.name, "rating": rating, "comment": comment})

    def _log(self, name: str, record: dict) -> None:
        with self._lock, open(self.s.log_dir / name, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

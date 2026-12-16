"""Offline evaluation.

Retrieval is scored at page level: a hit is a chunk whose (document, page) is one of
the gold pages of the question. Metrics: Hit@1, Hit@5, Hit@10 and MRR@10.
Questions of type "unanswerable" are skipped for retrieval and used to test refusals.

With a reranker, the refusals decided before any LLM call are also measured on every question:
* refused_by_company  the question names a company that is not in the corpus
* refused_by_score    the best reranker score is below the threshold

Answer-level metrics (needs an LLM provider):
* answerable_answered  share of answerable questions that were not refused
* unanswerable_refused share of unanswerable questions correctly refused
* numbers_exact        share of numeric questions whose expected figures all appear in the answer
* citation_precision   share of cited passages that come from a gold page
"""
from __future__ import annotations

import json
import re
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

from .bm25 import normalize
from .companies import absent_company
from .generate import REFUSAL_TEXT, Answer, Generator
from .retrieve import Filters, Retriever


@dataclass
class Question:
    id: str
    question: str
    type: str
    company: str | None
    year: int | None
    gold: set[tuple[str, int]]
    answer: str | None


def load_questions(path: Path) -> list[Question]:
    qs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        gold = {(g["doc_id"], int(p)) for g in d.get("gold", []) for p in g["pages"]}
        qs.append(Question(d["id"], d["question"], d.get("type", "text"), d.get("company"), d.get("year"),
                           gold, d.get("answer")))
    return qs


def retrieval_metrics(retriever: Retriever, questions: list[Question], mode: str, rerank: bool,
                      use_company_filter: bool = False, min_score: float = 0.15) -> dict:
    hits1 = hits5 = hits10 = 0
    rr = []
    lat = []
    misses = []
    best: dict[str, float | None] = {}
    qs = [q for q in questions if q.type != "unanswerable"]
    for q in qs:
        f = Filters(company=q.company if use_company_filter else None)
        t0 = time.time()
        hits = retriever.search(q.question, k=10, mode=mode, filters=f, rerank=rerank)
        lat.append((time.time() - t0) * 1000)
        best[q.id] = hits[0].rerank_score if hits else None
        found = [(retriever.index.chunks[h.idx].doc_id, retriever.index.chunks[h.idx].page) in q.gold for h in hits]
        first = next((i for i, ok in enumerate(found) if ok), None)
        hits1 += first is not None and first < 1
        hits5 += first is not None and first < 5
        hits10 += first is not None
        rr.append(1 / (first + 1) if first is not None else 0.0)
        if first is None:
            misses.append(q.id)
    n = max(len(qs), 1)
    out = {"mode": mode, "rerank": rerank, "company_filter": use_company_filter, "n": len(qs),
            "hit@1": round(hits1 / n, 3), "hit@5": round(hits5 / n, 3), "hit@10": round(hits10 / n, 3),
            "mrr@10": round(sum(rr) / n, 3), "latency_ms_p50": round(statistics.median(lat), 1) if lat else 0,
            "misses": misses}
    if rerank and retriever.reranker is not None:
        out["reranker"] = retriever.reranker.name
        out["refusals"] = _refusals(retriever, questions, mode, best, min_score)
    return out


def _refusals(retriever: Retriever, questions: list[Question], mode: str, best: dict, min_score: float) -> dict:
    corpus = {m["company"] for m in retriever.index.manifest["docs"].values()}
    res = {k: {"n": 0, "refused_by_company": [], "refused_by_score": []} for k in ("unanswerable", "answerable")}
    for q in questions:
        r = res["unanswerable" if q.type == "unanswerable" else "answerable"]
        r["n"] += 1
        if absent_company(q.question, corpus):
            r["refused_by_company"].append(q.id)
            continue
        if q.id not in best:
            hits = retriever.search(q.question, k=10, mode=mode, rerank=True)
            best[q.id] = hits[0].rerank_score if hits else None
        if best[q.id] is None or best[q.id] < min_score:
            r["refused_by_score"].append(q.id)
    return {**res, "best_scores": {k: None if v is None else round(v, 3) for k, v in best.items()}}


def _numbers(text: str) -> set[str]:
    t = normalize(text).replace(" ", " ")
    t = re.sub(r"(?<=\d)[ .](?=\d{3}\b)", "", t)          # 2 341 / 2.341 -> 2341
    return {n.replace(",", ".") for n in re.findall(r"\d+(?:[.,]\d+)?", t)}


def answer_metrics(retriever: Retriever, generator: Generator, questions: list[Question], top_k: int = 6) -> dict:
    answered = refused_ok = num_ok = num_total = cited = cited_gold = 0
    answerable = [q for q in questions if q.type != "unanswerable"]
    unanswerable = [q for q in questions if q.type == "unanswerable"]
    details = []
    tokens_in = tokens_out = 0
    cost = 0.0
    corpus = {m["company"] for m in retriever.index.manifest["docs"].values()}
    for q in questions:
        if absent_company(q.question, corpus):
            chunks, ans = [], Answer(REFUSAL_TEXT, True, [], reason="company_not_in_corpus")
        else:
            hits = retriever.search(q.question, k=top_k, mode="hybrid", rerank=True)
            chunks = [retriever.index.chunks[h.idx] for h in hits]
            ans = generator.answer(q.question, chunks, hits[0].rerank_score if hits else None)
        tokens_in += ans.usage.get("input_tokens", 0)
        tokens_out += ans.usage.get("output_tokens", 0)
        cost += ans.usage.get("cost_usd", 0.0)
        ok = None
        if q.type == "unanswerable":
            refused_ok += ans.refused
            ok = ans.refused
        else:
            answered += not ans.refused
            for i in ans.citations:
                cited += 1
                cited_gold += (chunks[i].doc_id, chunks[i].page) in q.gold
            if q.type == "number" and q.answer:
                num_total += 1
                exp = _numbers(q.answer)
                ok = bool(exp) and exp <= _numbers(ans.text)
                num_ok += ok
        details.append({"id": q.id, "refused": ans.refused, "reason": ans.reason, "ok": ok, "answer": ans.text})
    return {
        "answerable_answered": round(answered / max(len(answerable), 1), 3),
        "unanswerable_refused": round(refused_ok / max(len(unanswerable), 1), 3),
        "numbers_exact": round(num_ok / max(num_total, 1), 3), "n_numeric": num_total,
        "citation_precision": round(cited_gold / max(cited, 1), 3),
        "tokens_in": tokens_in, "tokens_out": tokens_out, "cost_usd": round(cost, 4),
        "details": details,
    }


def to_markdown(rows: list[dict], answers: dict | None, header: str) -> str:
    out = [header, "", "| Retrieval | Rerank | Chunk size | Hit@1 | Hit@5 | Hit@10 | MRR@10 | p50 latency |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        rr = f"`{r.get('reranker', 'yes')}`" if r["rerank"] else "no"
        out.append(f"| {r['mode']} | {rr} | {r.get('chunk_chars', '')} | "
                   f"{r['hit@1']:.2f} | {r['hit@5']:.2f} | {r['hit@10']:.2f} | {r['mrr@10']:.2f} | "
                   f"{r['latency_ms_p50']:.0f} ms |")
    refusals = [r for r in rows if r.get("refusals")]
    if refusals:
        out += ["", "| Reranker | Unanswerable refused | by company name | by low score | Answerable wrongly refused |",
                "|---|---|---|---|---|"]
        for r in refusals:
            u, a = r["refusals"]["unanswerable"], r["refusals"]["answerable"]
            by_name, by_score = len(u["refused_by_company"]), len(u["refused_by_score"])
            wrong = len(a["refused_by_company"]) + len(a["refused_by_score"])
            out.append(f"| `{r['reranker']}` ({r.get('chunk_chars', '')}) | {by_name + by_score}/{u['n']} | "
                       f"{by_name} | {by_score} | {wrong}/{a['n']} |")
    if answers:
        out += ["", "| Answer metric | Value |", "|---|---|",
                f"| Answerable questions answered | {answers['answerable_answered']:.0%} |",
                f"| Unanswerable questions refused | {answers['unanswerable_refused']:.0%} |",
                f"| Numeric answers exact ({answers['n_numeric']} q.) | {answers['numbers_exact']:.0%} |",
                f"| Citation precision (cited page is a gold page) | {answers['citation_precision']:.0%} |",
                f"| Cost of the full run | {answers['cost_usd']:.2f} $ |"]
    return "\n".join(out) + "\n"

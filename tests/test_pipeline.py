from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from rag.api import create_app
from rag.companies import absent_company
from rag.config import Settings
from rag.evaluate import _numbers, load_questions, retrieval_metrics, to_markdown
from rag.generate import REFUSAL_TEXT, Generator, _check_citations
from rag.index import Index
from rag.ingest import extract_pages, ingest_pdf, load_sources
from rag.models import HashingEmbedder
from rag.retrieve import Filters, Retriever
from rag.service import RagService, User


@pytest.fixture(scope="session")
def built(corpus, tmp_path_factory):
    idx_dir = tmp_path_factory.mktemp("index")
    index, report = Index.build(load_sources(corpus / "sources.csv"), corpus / "raw", idx_dir,
                                HashingEmbedder(256), chunk_chars=800, log=lambda *_: None)
    return index, report, idx_dir


def test_pages_and_tables_are_extracted(corpus):
    pages = extract_pages(corpus / "raw" / "alpha_2024.pdf")
    assert len(pages) == 6
    table_pages = [p.page for p in pages if p.tables]
    assert table_pages == [4]
    assert "Dette financière nette" in pages[3].tables[0]


def test_chunks_keep_page_section_and_drop_footer(corpus):
    meta = load_sources(corpus / "sources.csv")[0]
    chunks = ingest_pdf(meta, corpus / "raw", max_chars=800)
    debt = [c for c in chunks if "2 341 M€" in c.text and c.kind == "text"]
    assert debt and debt[0].page == 3 and debt[0].section.startswith("3. Endettement")
    assert not any("Document d'enregistrement universel" in c.text for c in chunks)
    tables = [c for c in chunks if c.kind == "table"]
    assert tables and tables[0].page == 4 and "|EBITDA|1 115|" in tables[0].text
    assert "Chiffre d'affaires" in tables[0].text


def test_incremental_build(built, corpus):
    index, report, idx_dir = built
    assert set(report.added) == {"alpha_2024", "boreal_2024"} and not report.failed
    assert index.vectors.shape == (len(index.chunks), 256)
    _, rep2 = Index.build(load_sources(corpus / "sources.csv"), corpus / "raw", idx_dir, HashingEmbedder(256),
                          chunk_chars=800, log=lambda *_: None)
    assert rep2.added == [] and set(rep2.unchanged) == {"alpha_2024", "boreal_2024"}
    reloaded = Index.load(idx_dir)
    assert len(reloaded.chunks) == len(index.chunks)
    assert np.allclose(reloaded.vectors, index.vectors)


def test_index_reload_survives_unicode_line_separators(built, tmp_path):
    index, _, _ = built
    chunk = replace(index.chunks[0], text="Dette nette\u2028au 31 d\u00e9cembre\u0085 2024")
    Index([chunk], index.vectors[:1], index.manifest).save(tmp_path)
    assert Index.load(tmp_path).chunks == [chunk]


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_retrieval_finds_the_right_page(built, mode):
    index, _, _ = built
    r = Retriever(index, HashingEmbedder(256))
    hits = r.search("dette financière nette 31 décembre 2024", k=5, mode=mode, rerank=False)
    pages = {(index.chunks[h.idx].doc_id, index.chunks[h.idx].page) for h in hits}
    assert ("alpha_2024", 3) in pages or ("alpha_2024", 4) in pages


def test_access_control_hides_documents(built):
    index, _, _ = built
    r = Retriever(index, HashingEmbedder(256))
    hits = r.search("covenants ratio de levier", k=10, mode="hybrid", filters=Filters(groups=["public"]), rerank=False)
    assert hits and all(index.chunks[h.idx].doc_id == "alpha_2024" for h in hits)
    hits = r.search("covenants ratio de levier", k=3, mode="hybrid", filters=Filters(groups=["analysts"]),
                    rerank=False)
    assert index.chunks[hits[0].idx].doc_id == "boreal_2024" and index.chunks[hits[0].idx].page == 3
    assert r.search("covenants", filters=Filters(groups=["nobody"])) == []


def test_absent_company_detection():
    corpus = {"Casino Guichard-Perrachon", "Forvia", "Elior Group"}
    assert absent_company("Quel est l'endettement financier net de Kering fin 2024 ?", corpus) == "Kering"
    assert absent_company("quelle est la dette d'hermes ?", corpus) == "Hermès"
    assert absent_company("Combien de magasins Casino exploite-t-il ?", corpus) is None
    assert absent_company("Quel est le levier d'Elior ?", corpus) is None
    assert absent_company("Quelle est l'exposition de Forvia à Stellantis ?", corpus) is None
    assert absent_company("Quels sont les covenants du crédit renouvelable ?", corpus) is None
    assert absent_company("Quels investissements dans l'énergie orange ?", corpus) is None
    # hidden from this user: refused like an absent company
    assert absent_company("Quelle est la dette de Forvia ?", {"Elior Group"}, corpus) == "Forvia"


def test_absent_company_is_refused_before_search_and_llm(built, tmp_path):
    index, _, idx_dir = built

    class Forbidden:
        def __getattr__(self, name):
            raise AssertionError("must not be called")

    s = Settings(data_dir=tmp_path, index_dir=idx_dir, log_dir=tmp_path / "logs", use_reranker=False)
    svc = RagService(s, index=index, embedder=HashingEmbedder(256), generator=Forbidden())
    svc.retriever = Forbidden()
    res = svc.ask("Quel est l'endettement financier net de Kering ?", User("ana", ["public", "analysts"]))
    assert res["refused"] and res["reason"] == "company_not_in_corpus" and res["answer"] == REFUSAL_TEXT
    assert res["sources"] == []
    hidden = svc.ask("Combien de magasins exploite Boreal Retail ?", User("guest", ["public"]))
    assert hidden["refused"] and hidden["answer"] == REFUSAL_TEXT


def test_citation_check_and_refusals():
    text, cited = _check_citations("La dette est de 2 341 M€ [2]. Voir aussi [9].", n=3)
    assert cited == [1] and "[9]" not in text
    g = Generator(Settings(llm_provider="none"))
    assert g.answer("q", [], None).refused
    from rag.ingest import Chunk
    c = Chunk("x:1:0", "x", "X", 2024, 1, "", "text", "texte", ["public"])
    low = g.answer("q", [c], best_rerank=0.01)
    assert low.refused and low.text == REFUSAL_TEXT and low.reason == "low_relevance"


def test_number_normalisation():
    assert _numbers("2 341 M€ et 2,1x") == {"2341", "2.1"}
    assert _numbers("2341") <= _numbers("La dette nette atteint 2 341 M€ [1].")


def test_eval_metrics(built, tmp_path):
    index, _, _ = built
    q = tmp_path / "q.jsonl"
    q.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in [
        {"id": "q1", "question": "Quel est le ratio de levier maximal imposé par le crédit renouvelable ?",
         "type": "number", "company": "Boreal Retail", "gold": [{"doc_id": "boreal_2024", "pages": [3]}],
         "answer": "3,5x"},
        {"id": "q2", "question": "Combien de magasins exploite Boreal ?", "type": "number",
         "gold": [{"doc_id": "boreal_2024", "pages": [1]}], "answer": "412"},
        {"id": "q3", "question": "Quel est le cours de bourse ?", "type": "unanswerable", "gold": []},
    ]), encoding="utf-8")
    m = retrieval_metrics(Retriever(index, HashingEmbedder(256)), load_questions(q), "bm25", False)
    assert m["n"] == 2 and m["hit@5"] == 1.0

    class ConstantReranker:
        name = "constant"

        def scores(self, query, passages):
            return np.full(len(passages), 0.01 if "bourse" in query else 0.9)

    m = retrieval_metrics(Retriever(index, HashingEmbedder(256), ConstantReranker()), load_questions(q), "bm25", True)
    assert m["refusals"]["unanswerable"]["refused_by_score"] == ["q3"]
    assert m["refusals"]["answerable"] == {"n": 2, "refused_by_company": [], "refused_by_score": []}
    assert "| `constant` (1200) | 1/1 | 0 | 1 | 0/2 |" in to_markdown([{**m, "chunk_chars": 1200}], None, "")


def test_api_end_to_end(built, tmp_path):
    index, _, idx_dir = built
    data = tmp_path / "data"
    data.mkdir()
    (data / "users.json").write_text(json.dumps({
        "k-public": {"name": "guest", "groups": ["public"]},
        "k-analyst": {"name": "ana", "groups": ["public", "analysts"]}}), encoding="utf-8")
    s = Settings(data_dir=data, index_dir=idx_dir, log_dir=tmp_path / "logs", llm_provider="none",
                 use_reranker=False)
    svc = RagService(s, index=index, embedder=HashingEmbedder(256))
    client = TestClient(create_app(service=svc, settings=s))

    assert client.get("/health").json()["documents"] == 2
    assert client.post("/ask", json={"question": "dette nette"}).status_code == 401
    docs = client.get("/documents", headers={"X-API-Key": "k-public"}).json()
    assert [d["doc_id"] for d in docs] == ["alpha_2024"]

    r = client.post("/ask", headers={"X-API-Key": "k-analyst"},
                    json={"question": "Combien de magasins exploite Boreal Retail ?", "company": "Boreal Retail"})
    body = r.json()
    assert r.status_code == 200 and not body["refused"]
    assert body["sources"][0]["company"] == "Boreal Retail" and body["sources"][0]["page"] == 1

    fb = client.post("/feedback", headers={"X-API-Key": "k-analyst"}, json={"query_id": body["query_id"], "rating": 1})
    assert fb.json() == {"ok": True}
    logs = (tmp_path / "logs" / "queries.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(logs[-1])["user"] == "ana"
    assert client.get("/").status_code == 200


def test_anthropic_provider_parsing(monkeypatch):
    import httpx

    from rag.ingest import Chunk

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["temperature"] == 0 and "[1]" in body["messages"][0]["content"]
        text = "La dette nette est de 2 341 M€ [1] [7]."
        return httpx.Response(200, json={"content": [{"type": "text", "text": text}],
                                         "usage": {"input_tokens": 1000, "output_tokens": 50}})

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    g = Generator(Settings(llm_provider="anthropic", llm_model="m", llm_price_in_per_mtok=1.0,
                           llm_price_out_per_mtok=5.0))
    g.client = httpx.Client(transport=httpx.MockTransport(handler))
    c = Chunk("a:3:0", "a", "Alpha", 2024, 3, "", "text", "dette 2 341 M€", ["public"])
    ans = g.answer("Dette nette ?", [c], best_rerank=0.9)
    assert not ans.refused and ans.citations == [0] and "[7]" not in ans.text
    assert ans.usage == {"input_tokens": 1000, "output_tokens": 50, "cost_usd": 0.00125}

    def not_found(request):
        return httpx.Response(200, json={"content": [{"type": "text", "text": "NOT_FOUND"}], "usage": {}})

    g.client = httpx.Client(transport=httpx.MockTransport(not_found))
    assert g.answer("Cours de bourse ?", [c], 0.9).reason == "llm_not_found"

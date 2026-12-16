"""Command line entry point.

  python -m rag.cli ingest                 build or update the index from data/sources.csv
  python -m rag.cli ask "question" [--company X] [--year 2024]
  python -m rag.cli eval [--chunk-sizes 600,1200,2000] [--rerankers A,B] [--answers]
  python -m rag.cli serve [--port 8000]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import get_settings


def cmd_ingest(args, s) -> None:
    from .index import Index
    from .ingest import load_sources
    from .models import load_embedder

    docs = load_sources(s.sources_csv)
    print(f"{len(docs)} documents in {s.sources_csv}")
    _, rep = Index.build(docs, s.raw_dir, s.index_dir, load_embedder(s.embedder), s.chunk_chars)
    print(f"Done in {rep.seconds}s: {rep.n_chunks} chunks | new/changed {len(rep.added)} | "
          f"unchanged {len(rep.unchanged)} | removed {len(rep.removed)}")
    for d, err in rep.failed.items():
        print(f"  FAILED {d}: {err}", file=sys.stderr)


def cmd_ask(args, s) -> None:
    from .service import RagService, User

    res = RagService(s).ask(args.question, User("cli", ["public", "analysts", "admin"]), args.company, args.year)
    print(res["answer"], "\n")
    for src in res["sources"]:
        mark = "*" if src["cited"] else " "
        print(f"{mark}[{src['n']}] {src['company']} {src['year']} p.{src['page']} {src['section'][:60]}")
    print(f"\n{res['timings_ms']} {res['usage']}")


def cmd_eval(args, s) -> None:
    from .evaluate import answer_metrics, load_questions, retrieval_metrics, to_markdown
    from .generate import Generator
    from .index import Index
    from .ingest import load_sources
    from .models import CrossEncoderReranker, load_embedder
    from .retrieve import Retriever

    questions = load_questions(Path(args.questions))
    embedder = load_embedder(s.embedder)
    reranker = CrossEncoderReranker(s.reranker) if s.use_reranker else None
    others = [n for n in args.rerankers.split(",") if n and n != s.reranker] if reranker else []
    rows: list[dict] = []
    if args.answers and s.llm_provider == "none":
        sys.exit("--answers needs an LLM: set LLM_PROVIDER and LLM_MODEL (see .env.example).")
    extra = [int(x) for x in args.chunk_sizes.split(",")] if args.chunk_sizes else []
    sizes = [s.chunk_chars] + [x for x in extra if x != s.chunk_chars]   # main index first
    main_retriever = None
    for size in sizes:
        if size == s.chunk_chars:
            index = Index.load(s.index_dir)
        else:
            idx_dir = Path(args.work_dir) / f"chunks_{size}"
            index, _ = Index.build(load_sources(s.sources_csv), s.raw_dir, idx_dir, embedder, size)
        r = Retriever(index, embedder, reranker, s.candidates, s.rrf_k)
        configs = [("bm25", False), ("dense", False), ("hybrid", False)]
        if reranker:
            configs.append(("hybrid", True))
        if size != s.chunk_chars:
            configs = [("hybrid", bool(reranker))]
        for mode, rr in configs:
            m = retrieval_metrics(r, questions, mode, rr, min_score=s.min_rerank_score)
            m["chunk_chars"] = size
            rows.append(m)
            print(json.dumps({k: v for k, v in m.items() if k != "misses"}))
        if size == s.chunk_chars:
            for name in others:          # one at a time: cross-encoders are the heaviest models
                alt = Retriever(index, embedder, CrossEncoderReranker(name), s.candidates, s.rrf_k)
                m = {**retrieval_metrics(alt, questions, "hybrid", True, min_score=s.min_rerank_score),
                     "chunk_chars": size}
                rows.append(m)
                print(json.dumps({k: v for k, v in m.items() if k != "misses"}))
                del alt                  # free it before loading the next one
        if size == s.chunk_chars:
            main_retriever = r

    answers = None
    if args.answers:
        answers = answer_metrics(main_retriever, Generator(s), questions, s.top_k)
        print(json.dumps({k: v for k, v in answers.items() if k != "details"}))

    n_docs = len(main_retriever.index.manifest["docs"])
    header = (f"Evaluated on {len(questions)} questions over {n_docs} documents "
              f"({len(main_retriever.index.chunks)} chunks), embedder `{s.embedder}`"
              + (f", default reranker `{s.reranker}`" if reranker else "") + ".")
    out = Path(args.out)
    out.write_text(to_markdown(rows, answers, header), encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps({"retrieval": rows, "answers": answers}, indent=2,
                                                   ensure_ascii=False), encoding="utf-8")
    print(f"Written {out}")


def cmd_serve(args, s) -> None:
    import uvicorn

    uvicorn.run("rag.api:app", host=args.host, port=args.port)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="rag")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest")
    a = sub.add_parser("ask")
    a.add_argument("question")
    a.add_argument("--company")
    a.add_argument("--year", type=int)
    e = sub.add_parser("eval")
    e.add_argument("--questions", default="eval/questions.jsonl")
    e.add_argument("--chunk-sizes", default="")
    e.add_argument("--rerankers", default="", help="other cross-encoders to compare on the main index")
    e.add_argument("--answers", action="store_true", help="also score generated answers (needs an LLM)")
    e.add_argument("--work-dir", default="index_eval")
    e.add_argument("--out", default="eval/results.md")
    sv = sub.add_parser("serve")
    sv.add_argument("--host", default="0.0.0.0")
    sv.add_argument("--port", type=int, default=8000)
    args = p.parse_args(argv)
    s = get_settings()
    {"ingest": cmd_ingest, "ask": cmd_ask, "eval": cmd_eval, "serve": cmd_serve}[args.cmd](args, s)


if __name__ == "__main__":
    main()

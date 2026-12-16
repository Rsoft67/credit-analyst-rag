# Credit Analyst RAG

Question answering over French companies' annual reports (Universal Registration Documents), built for the
questions a credit analyst actually asks: *What is the net debt at year end? Which covenants apply to the
revolving credit facility? What refinancing risks does management disclose?*

Every answer cites the document and the page it comes from. The system is designed to refuse when the reports do not
contain the answer; how well that works today is measured below, and it is the weakest point.

Real output on the corpus, in the default extractive mode (no LLM: it returns the best passages, not a written answer):

```
Q: À combien s'élève la dette financière nette d'Accor à fin 2024 ?

Passages les plus pertinents :
- Accor 2024 | p.364 | COMMENTAIRES SUR LES COMPTES ET ÉVÉNEMENTS POST-CLÔTURE [1]
- Accor 2024 | p.410 | 11.2.1. Dette financière nette [2]
- Accor 2024 | p.360 | CHAPITRE [3]
```

Page 364 reads: « La Dette Financière Nette du Groupe au 31 décembre 2024 s'établit à 2 495 millions d'euros ».

## Why this project

Annual reports are a hard case for retrieval-augmented generation:

- **Length**: 340 to 566 pages each in this corpus (4,790 pages in total), mostly irrelevant to any single question.
- **Tables**: the key figures live in financial statements. Naive text extraction turns them into a stream of
  numbers with no row or column meaning.
- **Exact figures**: an answer that is "almost right" (wrong year, wrong unit, group vs. parent company) is wrong.
- **Traceability**: an analyst must be able to check the source in seconds.

The project focuses on those four points rather than on the chat interface.

## Architecture

```
PDFs ──► ingestion ──► chunks + metadata ──► index (BM25 + embeddings)
          │  page-aware text                          │
          │  tables kept whole, as Markdown           ▼
          │  running headers/footers removed    hybrid search (RRF)
          │  section heading attached           filters: company, year, access groups
                                                      │
                                                      ▼
                                             cross-encoder reranking
                                                      │
                                       best score < threshold ──► "not found" (no LLM call)
                                                      │
                                                      ▼
                                        LLM answer with [n] citations
                                        invalid citations removed; no valid citation ──► "not found"
                                                      │
                                                      ▼
                                  FastAPI (/ask, /documents, /feedback) + web UI + JSONL logs
```

| Component | Choice | Reason |
|---|---|---|
| PDF parsing | PyMuPDF, `find_tables()` on pages dense in figures | Fast, keeps page numbers, extracts tables as Markdown |
| Chunking | Paragraph-based, ~1,200 characters, section heading attached; tables never split mid-row | Keeps figures next to their labels |
| Keyword search | BM25 (own implementation, French tokenizer) | Company names, accounting terms and exact figures |
| Dense search | `intfloat/multilingual-e5-small` | Good French quality at a CPU-friendly size |
| Fusion | Reciprocal Rank Fusion (k = 60) | No score calibration needed between BM25 and cosine |
| Reranking | `BAAI/bge-reranker-v2-m3` | Multilingual cross-encoder; its score also drives the "not found" decision |
| Generation | Anthropic, OpenAI, Ollama or none (extractive) | Plain HTTP calls, no SDK lock-in; temperature 0 |
| Storage | NumPy matrix + JSONL, incremental updates by SHA-256 | Tens of thousands of chunks fit in memory; the `Index` class isolates storage so pgvector or Qdrant can replace it |

### Production features

- **Access control**: each document belongs to groups (`public`, `analysts`...). Users authenticate with an API
  key mapped to groups, and filtering happens *before* ranking, so restricted text never reaches the LLM.
- **Grounding checks in code**: refusal below a reranker threshold, removal of citations that point to no
  passage, refusal when an answer has no valid citation.
- **Incremental indexing**: only new or modified PDFs are parsed and embedded; removed ones are dropped;
  changing the embedder or chunk size triggers a full rebuild.
- **Observability**: every query is logged (user, filters, pages retrieved, best rerank score, latency per stage,
  tokens and cost). Thumbs up/down feedback is logged with the query id.
- **Deployment**: Docker image with models baked in (no network needed at start), health check, non-root user,
  docker-compose with the index mounted read-only. CI runs the linter and the test suite on every push.

## Data

10 Universal Registration Documents (4,790 pages) for fiscal years ending in 2024, from the companies'
investor-relations websites: Accor, Atos, Casino, Elior, Engie, Fnac Darty, Forvia, LVMH, Michelin and Rexel (list and URLs in [`data/sources.csv`](data/sources.csv)). The PDFs themselves are not committed.

The corpus mixes large investment-grade groups with companies that went through financial restructuring, so
that questions about covenants, liquidity and refinancing have real material. To demonstrate access control,
three documents (Atos, Casino, Elior) are assigned to the `analysts` group only.

## Evaluation

The question set ([`eval/questions.jsonl`](eval/questions.jsonl)) was written by reading report pages, not by
looking at what the system retrieves, to avoid flattering the retriever. Its 40 questions (15 number, 8 table,
12 text, 5 unanswerable) each list their gold pages.

| Type | Example |
|---|---|
| number | Net financial debt at 31 December 2024 |
| table | A line of the consolidated income statement or balance sheet |
| text | Main liquidity risks, covenant definitions, dividend policy |
| unanswerable | Plausible questions whose answer is not in the corpus (must be refused) |

Retrieval is scored at page level (Hit@k, MRR@10). The code can also score
answers (refusals, exact figures, citation precision) with `--answers`; that part needs an LLM key and has not been
run yet, so no answer-quality figure is reported here.

<!-- RESULTS:START -->
Evaluated on 40 questions over 10 documents (25001 chunks), embedder `intfloat/multilingual-e5-small`, reranker `BAAI/bge-reranker-v2-m3`.

| Retrieval | Rerank | Chunk size | Hit@1 | Hit@5 | Hit@10 | MRR@10 | p50 latency |
|---|---|---|---|---|---|---|---|
| bm25 | no | 1200 | 0.49 | 0.80 | 0.89 | 0.62 | 6 ms |
| dense | no | 1200 | 0.37 | 0.71 | 0.80 | 0.53 | 13 ms |
| hybrid | no | 1200 | 0.49 | 0.80 | 0.86 | 0.63 | 28 ms |
| hybrid | yes | 1200 | 0.66 | 0.91 | 0.91 | 0.76 | 25337 ms |
<!-- RESULTS:END -->

Retrieval scores cover the 35 answerable questions, with no company filter. Measured on a desktop CPU (Ryzen 7 9700X, no GPU).

- **Reranking is what improves the ranking.** Hit@1 goes from 0.49 to 0.66 and MRR@10 from 0.63 to 0.76; a correct page is
  in the top 5 for 32 of 35 questions.
- **It is slow on CPU.** The median goes from 28 ms to about 25 s per question, too slow for interactive use.
- **Fusion alone adds almost nothing here.** BM25 and hybrid search have the same Hit@1 (0.49) and Hit@5 (0.80), and BM25 is
  slightly ahead on Hit@10 (0.89 against 0.86). The small embedding model alone is the weakest option.
- **Refusal does not work yet with the threshold alone.** The best passage for each of the 5 unanswerable questions scored
  between 0.32 and 0.98, above the 0.15 threshold, so none was refused. Asked about Kering, which is not in the corpus, the
  system returned debt pages from Engie, Atos and Accor.

With 35 questions, one question is worth about 3 points, so small gaps mean little. After this run, reviewing the misses
showed that three valid gold pages were missing (Casino p. 14 and 19, Atos p. 342). They were added to the question set but
the evaluation was not re-run: the scores above use the earlier labels and can only be equal or higher with the new ones.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[models,dev]"

python scripts/download_reports.py        # PDFs listed in data/sources.csv -> data/raw/
python -m rag.cli ingest                  # build or update the index
python -m rag.cli ask "Quelle est la dette financière nette d'Accor au 31 décembre 2024 ?"
python -m rag.cli serve                   # http://localhost:8000
```

To get written answers instead of the extractive mode, copy `.env.example` to `.env` and set `LLM_PROVIDER` and
`LLM_MODEL` (plus the matching API key). To protect the API, copy `data/users.example.json` to `data/users.json`.

Evaluation:

```bash
python -m rag.cli eval                                      # retrieval only (results above)
python -m rag.cli eval --chunk-sizes 600,1200,2000          # also compare chunk sizes (rebuilds the index; not run yet)
python -m rag.cli eval --answers                            # + answer metrics (needs an LLM)
python scripts/update_readme.py
```

Docker (configuration provided, image not built or tested yet):

```bash
python -m rag.cli ingest          # the container serves an index built on the host
docker compose up --build
```

Tests (synthetic PDFs generated on the fly, no model download needed):

```bash
pytest -q
```

## Project layout

```
src/rag/
  ingest.py     PDF -> pages -> chunks (text and tables, page numbers, sections)
  index.py      on-disk index, incremental build
  bm25.py       BM25 and French tokenizer
  models.py     embedder and reranker wrappers
  retrieve.py   hybrid search, RRF, access filters, reranking
  generate.py   prompt, providers, citation checks, refusals
  service.py    retrieval + generation + logging
  api.py        FastAPI app and authentication
  evaluate.py   retrieval and answer metrics
  cli.py        ingest / ask / eval / serve
scripts/        download_reports.py, update_readme.py
eval/           questions and results
tests/          end-to-end tests on synthetic reports
```

## Limits and next steps

- The refusal threshold (0.15) is too permissive for this corpus. It needs calibrating on a larger, separate set of
  unanswerable questions, plus a check that the company named in the question is in the index.
- Reranking is too slow for interactive use on CPU. Options to test: fewer candidates, a smaller reranker, or a GPU.
- Section headings are sometimes wrong (running titles such as "CHAPITRE" are picked up as headings).
- Scanned PDFs would need OCR; the current corpus is born-digital.
- Tables spanning two pages are indexed as two tables.
- Questions comparing many companies at once ("rank the 10 groups by leverage") need structured extraction
  into a table rather than retrieval; that would be the natural next step.

## Author

Robin Khatib. Built with the help of an AI coding assistant.

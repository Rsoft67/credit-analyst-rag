"""PDF ingestion: page-aware text and table extraction, then structure-aware chunking.

Annual reports are long (340-566 pages in this corpus), mix prose with dense financial tables and
repeat headers/footers on every page. Three choices follow from that:

* every chunk keeps its page number, so answers can cite "p. 214";
* tables are extracted separately and kept whole as Markdown, because splitting a
  balance sheet in the middle destroys the row/column meaning;
* prose is cut on paragraph boundaries and carries the nearest section heading,
  which gives the retriever context the paragraph alone does not have.
"""
from __future__ import annotations

import csv
import hashlib
import html
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pymupdf

NUMBER_RE = re.compile(r"\d[\d  .,]*")
MIN_NUMBERS_FOR_TABLES = 12
HEADING_RE = re.compile(r"^(\d+(\.\d+){0,3}\.?\s+\S.{2,90}|[A-ZÀ-Ý0-9][A-ZÀ-Ý0-9 ,'’&/()\-]{4,90})$")


@dataclass
class DocMeta:
    doc_id: str
    file: str
    company: str
    year: int
    doc_type: str = "annual_report"
    groups: list[str] = field(default_factory=lambda: ["public"])
    url: str = ""


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    company: str
    year: int
    page: int            # 1-based, as printed by PDF viewers
    section: str
    kind: str            # "text" | "table"
    text: str
    groups: list[str]

    def to_dict(self) -> dict:
        return asdict(self)

    def header(self) -> str:
        """Context line prepended before embedding/BM25 so the chunk is self-describing."""
        sec = f" | {self.section}" if self.section else ""
        return f"{self.company} {self.year} | p.{self.page}{sec}"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_sources(sources_csv: Path) -> list[DocMeta]:
    """Read data/sources.csv (file, company, year, doc_type, groups, url)."""
    docs = []
    with open(sources_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            file = row["file"].strip()
            if not file:
                continue
            groups = [g.strip() for g in (row.get("groups") or "public").split("|") if g.strip()]
            docs.append(DocMeta(
                doc_id=Path(file).stem,
                file=file,
                company=row["company"].strip(),
                year=int(row["year"]),
                doc_type=(row.get("doc_type") or "annual_report").strip(),
                groups=groups,
                url=(row.get("url") or "").strip(),
            ))
    return docs


# ---------------------------------------------------------------- extraction

@dataclass
class PageContent:
    page: int
    lines: list[str]
    tables: list[str]


def _in_any(rect: pymupdf.Rect, boxes: list[pymupdf.Rect]) -> bool:
    return any(rect.intersects(b) for b in boxes)


def extract_pages(pdf_path: Path, find_tables: bool = True) -> list[PageContent]:
    pages: list[PageContent] = []
    with pymupdf.open(pdf_path) as doc:
        for i, page in enumerate(doc):
            tables_md: list[str] = []
            boxes: list[pymupdf.Rect] = []
            # Table detection is the slow step (~0.1-0.5 s/page): only run it on pages dense in figures.
            if find_tables and len(NUMBER_RE.findall(page.get_text())) >= MIN_NUMBERS_FOR_TABLES:
                try:
                    for tab in page.find_tables().tables:
                        md = html.unescape(tab.to_markdown(clean=True)).strip()
                        # Ignore "tables" that are really layout grids with almost no cells.
                        if md and md.count("|") >= 6 and len(md) > 40:
                            tables_md.append(md)
                            boxes.append(pymupdf.Rect(tab.bbox))
                except Exception:  # table detection is best-effort; text still goes through
                    pass
            lines: list[str] = []
            for block in page.get_text("blocks", sort=True):
                x0, y0, x1, y1, text = block[:5]
                if block[6] != 0:          # image block
                    continue
                if boxes and _in_any(pymupdf.Rect(x0, y0, x1, y1), boxes):
                    continue
                text = re.sub(r"[ \t ]+", " ", text).strip()
                if text:
                    lines.append(text)
            pages.append(PageContent(page=i + 1, lines=lines, tables=tables_md))
    return pages


def _boilerplate(pages: list[PageContent], min_share: float = 0.3) -> set[str]:
    """Lines repeated on a large share of pages (running headers, footers)."""
    if len(pages) < 5:
        return set()
    counts = Counter()
    for p in pages:
        counts.update({re.sub(r"\d+", "#", line) for line in p.lines if len(line) < 120})
    limit = max(3, int(len(pages) * min_share))
    return {line for line, c in counts.items() if c >= limit}


# ------------------------------------------------------------------ chunking

def _is_heading(line: str) -> bool:
    return len(line) <= 95 and "\n" not in line and bool(HEADING_RE.match(line)) and not line.endswith(".")


def chunk_document(meta: DocMeta, pages: list[PageContent], max_chars: int = 1200,
                   overlap_paragraphs: int = 1) -> list[Chunk]:
    noise = _boilerplate(pages)
    chunks: list[Chunk] = []
    section = ""

    def add(page: int, kind: str, text: str) -> None:
        n = len(chunks)
        chunks.append(Chunk(
            chunk_id=f"{meta.doc_id}:{page}:{n}",
            doc_id=meta.doc_id, company=meta.company, year=meta.year,
            page=page, section=section, kind=kind, text=text.strip(), groups=meta.groups,
        ))

    for p in pages:
        buf: list[str] = []
        size = 0
        for line in p.lines:
            if re.sub(r"\d+", "#", line) in noise or re.fullmatch(r"\d{1,4}", line):
                continue
            if _is_heading(line):
                if buf:
                    add(p.page, "text", "\n".join(buf))
                    buf, size = [], 0
                section = line
                continue
            if size + len(line) > max_chars and buf:
                add(p.page, "text", "\n".join(buf))
                buf = buf[-overlap_paragraphs:] if overlap_paragraphs else []
                size = sum(len(x) for x in buf)
            buf.append(line)
            size += len(line)
        if buf:
            add(p.page, "text", "\n".join(buf))
        for t in p.tables:
            # Very long tables are split by rows, repeating the header row each time.
            rows = t.splitlines()
            head, body = rows[:2], rows[2:]
            part: list[str] = []
            for r in body:
                if part and sum(len(x) for x in head + part) + len(r) > max_chars * 2:
                    add(p.page, "table", "\n".join(head + part))
                    part = []
                part.append(r)
            add(p.page, "table", "\n".join(head + part))
    # Drop fragments too short to carry information (page numbers, stray labels).
    return [c for c in chunks if len(c.text) >= 40]


def ingest_pdf(meta: DocMeta, raw_dir: Path, max_chars: int = 1200, overlap_paragraphs: int = 1) -> list[Chunk]:
    pages = extract_pages(raw_dir / meta.file)
    return chunk_document(meta, pages, max_chars=max_chars, overlap_paragraphs=overlap_paragraphs)

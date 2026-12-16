"""On-disk index: chunks (JSONL) + normalized embeddings (NPY) + manifest.

A few hundred annual reports give tens of thousands of chunks: a NumPy matrix is
fast enough for exact cosine search and keeps the project easy to run anywhere.
The `Index` class is the only place that knows the storage format, so swapping in
pgvector or Qdrant later means rewriting this file only.

Updates are incremental: a document is re-processed only when its SHA-256 changes;
removed documents are dropped. Changing the embedder or chunk size forces a rebuild.
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .bm25 import BM25, tokenize
from .ingest import Chunk, DocMeta, ingest_pdf, sha256
from .models import Embedder


@dataclass
class BuildReport:
    added: list[str]
    unchanged: list[str]
    removed: list[str]
    failed: dict[str, str]
    n_chunks: int
    seconds: float


class Index:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, manifest: dict):
        self.chunks = chunks
        self.vectors = vectors
        self.manifest = manifest
        self.bm25 = BM25([tokenize(c.header() + "\n" + c.text) for c in chunks])
        self.by_id = {c.chunk_id: i for i, c in enumerate(chunks)}

    # ------------------------------------------------------------ persistence
    @staticmethod
    def paths(index_dir: Path) -> tuple[Path, Path, Path]:
        return index_dir / "chunks.jsonl", index_dir / "vectors.npy", index_dir / "manifest.json"

    @classmethod
    def load(cls, index_dir: Path) -> Index:
        cj, vp, mp = cls.paths(index_dir)
        if not mp.exists():
            raise FileNotFoundError(f"No index in {index_dir}. Run `python -m rag.cli ingest` first.")
        manifest = json.loads(mp.read_text(encoding="utf-8"))
        # Not splitlines(): PDF text can hold U+2029 and similar separators, which json.dumps leaves unescaped.
        chunks = [Chunk(**json.loads(line)) for line in cj.read_text(encoding="utf-8").split("\n") if line.strip()]
        vectors = np.load(vp) if vp.exists() else np.zeros((len(chunks), 0), np.float32)
        return cls(chunks, vectors, manifest)

    def save(self, index_dir: Path) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        cj, vp, mp = self.paths(index_dir)
        tmp = cj.with_suffix(".tmp")
        tmp.write_text("\n".join(json.dumps(c.to_dict(), ensure_ascii=False) for c in self.chunks), encoding="utf-8")
        tmp.replace(cj)
        np.save(vp, self.vectors)
        mp.write_text(json.dumps(self.manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    # -------------------------------------------------------------- building
    @classmethod
    def build(cls, docs: list[DocMeta], raw_dir: Path, index_dir: Path, embedder: Embedder,
              chunk_chars: int = 1200, overlap_paragraphs: int = 1, log=print) -> tuple[Index, BuildReport]:
        t0 = time.time()
        old: Index | None = None
        try:
            old = cls.load(index_dir)
            same_cfg = (old.manifest.get("embedder") == embedder.name
                        and old.manifest.get("chunk_chars") == chunk_chars)
            if not same_cfg:
                log("Embedder or chunk size changed: full rebuild.")
                old = None
        except FileNotFoundError:
            pass

        old_docs = old.manifest["docs"] if old else {}
        keep_chunks: list[Chunk] = []
        keep_vecs: list[np.ndarray] = []
        new_chunks: list[Chunk] = []
        report = BuildReport([], [], [], {}, 0, 0.0)
        docs_manifest: dict[str, dict] = {}
        to_ingest: list[DocMeta] = []

        wanted = {d.doc_id for d in docs}
        report.removed = [d for d in old_docs if d not in wanted]

        for meta in docs:
            path = raw_dir / meta.file
            if not path.exists():
                report.failed[meta.doc_id] = "file missing"
                continue
            digest = sha256(path)
            entry = {"file": meta.file, "company": meta.company, "year": meta.year, "sha256": digest,
                     "groups": meta.groups, "doc_type": meta.doc_type, "url": meta.url}
            prev = old_docs.get(meta.doc_id)
            if old and prev and prev["sha256"] == digest:
                idx = [i for i, c in enumerate(old.chunks) if c.doc_id == meta.doc_id]
                for i in idx:
                    c = old.chunks[i]
                    c.groups = meta.groups  # access rights can change without the file changing
                    keep_chunks.append(c)
                    keep_vecs.append(old.vectors[i])
                entry["n_chunks"] = len(idx)
                report.unchanged.append(meta.doc_id)
            else:
                to_ingest.append(meta)
            docs_manifest[meta.doc_id] = entry

        # PDF parsing is CPU-bound and independent per document: use all cores.
        workers = max(1, min(len(to_ingest), (os.cpu_count() or 2) - 1))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {m.doc_id: pool.submit(ingest_pdf, m, raw_dir, chunk_chars, overlap_paragraphs)
                       for m in to_ingest}
            for doc_id, fut in futures.items():
                try:
                    chunks = fut.result()
                except Exception as e:  # noqa: BLE001 - one broken PDF must not stop the build
                    report.failed[doc_id] = f"{type(e).__name__}: {e}"
                    docs_manifest.pop(doc_id, None)
                    continue
                new_chunks.extend(chunks)
                docs_manifest[doc_id]["n_chunks"] = len(chunks)
                report.added.append(doc_id)
                log(f"  {doc_id}: {len(chunks)} chunks")

        if new_chunks:
            log(f"Embedding {len(new_chunks)} new chunks with {embedder.name} ...")
            new_vecs = embedder.embed_passages([c.header() + "\n" + c.text for c in new_chunks])
        else:
            new_vecs = np.zeros((0, embedder.dim), np.float32)

        chunks = keep_chunks + new_chunks
        kept = np.stack(keep_vecs) if keep_vecs else np.zeros((0, embedder.dim), np.float32)
        vectors = np.vstack([kept, new_vecs]).astype(np.float32)
        manifest = {"embedder": embedder.name, "dim": embedder.dim, "chunk_chars": chunk_chars,
                    "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "docs": docs_manifest}
        index = cls(chunks, vectors, manifest)
        index.save(index_dir)
        report.n_chunks = len(chunks)
        report.seconds = round(time.time() - t0, 1)
        return index, report

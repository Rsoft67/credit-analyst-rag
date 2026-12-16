"""Download the PDFs listed in data/sources.csv into data/raw/.

Each row needs `file` and `url`. Files already present are skipped. A download is
kept only if it really is a PDF (magic bytes), to catch HTML error pages.

    python scripts/download_reports.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "data" / "sources.csv"
RAW = ROOT / "data" / "raw"
HEADERS = {"User-Agent": "Mozilla/5.0 (credit-analyst-rag research project)"}


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    failed = 0
    with open(SOURCES, newline="", encoding="utf-8") as f, httpx.Client(follow_redirects=True, timeout=120,
                                                                        headers=HEADERS) as client:
        for row in csv.DictReader(f):
            dest = RAW / row["file"]
            if dest.exists() and dest.stat().st_size > 0:
                print(f"skip  {dest.name}")
                continue
            try:
                r = client.get(row["url"])
                r.raise_for_status()
                if not r.content.startswith(b"%PDF"):
                    raise ValueError(f"not a PDF (content-type {r.headers.get('content-type')})")
                dest.write_bytes(r.content)
                print(f"ok    {dest.name}  {len(r.content) / 1e6:.1f} MB")
            except Exception as e:
                failed += 1
                print(f"FAIL  {row['file']}: {e}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

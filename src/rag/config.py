"""Runtime settings, read from environment variables (see .env.example)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def load_dotenv(path: Path = Path(".env")) -> None:
    """Minimal .env reader (KEY=VALUE lines). Real environment variables take precedence."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            if value.strip():
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(_env("RAG_DATA_DIR", "data")))
    index_dir: Path = field(default_factory=lambda: Path(_env("RAG_INDEX_DIR", "index")))
    log_dir: Path = field(default_factory=lambda: Path(_env("RAG_LOG_DIR", "logs")))

    # Chunking
    chunk_chars: int = field(default_factory=lambda: int(_env("RAG_CHUNK_CHARS", "1200")))
    chunk_overlap_paragraphs: int = 1

    # Models
    embedder: str = field(default_factory=lambda: _env("RAG_EMBEDDER", "intfloat/multilingual-e5-small"))
    reranker: str = field(default_factory=lambda: _env("RAG_RERANKER", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"))
    use_reranker: bool = field(default_factory=lambda: _env("RAG_USE_RERANKER", "1") == "1")

    # Retrieval
    candidates: int = 50          # pool size per retriever before fusion
    top_k: int = 6                # passages sent to the LLM
    rrf_k: int = 60
    # Below this reranker score (sigmoid, 0-1) the system answers "not found".
    min_rerank_score: float = field(default_factory=lambda: float(_env("RAG_MIN_RERANK_SCORE", "0.15")))

    # Generation
    # anthropic | openai | ollama | none
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "none"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", ""))
    llm_price_in_per_mtok: float = field(default_factory=lambda: float(_env("LLM_PRICE_IN_PER_MTOK", "0")))
    llm_price_out_per_mtok: float = field(default_factory=lambda: float(_env("LLM_PRICE_OUT_PER_MTOK", "0")))
    ollama_url: str = field(default_factory=lambda: _env("OLLAMA_URL", "http://localhost:11434"))

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def sources_csv(self) -> Path:
        return self.data_dir / "sources.csv"

    @property
    def users_json(self) -> Path:
        return self.data_dir / "users.json"


def get_settings() -> Settings:
    load_dotenv()
    return Settings()

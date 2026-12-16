"""FastAPI app: /ask, /documents, /feedback, /health and a minimal web UI.

Authentication is a simple API key -> user/groups mapping read from data/users.json.
Without that file the API runs in open demo mode with the "public" group only.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .config import Settings, get_settings
from .service import RagService, User

STATIC = Path(__file__).parent / "static"


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    company: str | None = None
    year: int | None = None
    mode: str = "hybrid"


class FeedbackRequest(BaseModel):
    query_id: str
    rating: int = Field(ge=-1, le=1)   # -1 bad, 1 good
    comment: str = Field(default="", max_length=2000)


def create_app(service: RagService | None = None, settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(title="Credit Analyst RAG", version="1.0")

    @lru_cache(maxsize=1)
    def svc() -> RagService:
        return service or RagService(settings)

    def users() -> dict:
        p = settings.users_json
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def current_user(x_api_key: str | None = Header(default=None)) -> User:
        table = users()
        if not table:
            return User("anonymous", ["public"])
        u = table.get(x_api_key or "")
        if not u:
            raise HTTPException(401, "Invalid or missing X-API-Key")
        return User(u["name"], u["groups"])

    @app.get("/health")
    def health():
        s = svc()
        return {"status": "ok", "documents": len(s.index.manifest["docs"]), "chunks": len(s.index.chunks),
                "embedder": s.index.manifest["embedder"], "built_at": s.index.manifest.get("built_at")}

    @app.get("/documents")
    def documents(user: User = Depends(current_user)):
        return svc().documents(user)

    @app.post("/ask")
    def ask(req: AskRequest, user: User = Depends(current_user)):
        if req.mode not in ("bm25", "dense", "hybrid"):
            raise HTTPException(422, "mode must be bm25, dense or hybrid")
        return svc().ask(req.question, user, req.company, req.year, req.mode)

    @app.post("/feedback")
    def feedback(req: FeedbackRequest, user: User = Depends(current_user)):
        svc().feedback(req.query_id, user, req.rating, req.comment)
        return {"ok": True}

    @app.get("/")
    def ui():
        return FileResponse(STATIC / "index.html")

    return app


app = create_app()

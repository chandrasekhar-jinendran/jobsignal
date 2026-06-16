"""FastAPI app wiring config → store → registry → RAG pipeline."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .config import get_settings
from .ingest import PostingRegistry
from .llm import make_llm
from .rag import RagPipeline
from .store import make_store

STATIC_DIR = Path(__file__).parent / "static"


class PostingIn(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    company: str = Field(default="", max_length=200)
    text: str = Field(min_length=20)


class ChatIn(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


def create_app() -> FastAPI:
    settings = get_settings()
    store = make_store(settings.store_backend, settings.data_dir)
    registry = PostingRegistry(settings.data_dir, store)
    llm = make_llm(settings)
    rag = RagPipeline(store, llm, settings.top_k)

    app = FastAPI(title="JobSignal", version="0.1.0")

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    def health():
        return {
            "status": "ok",
            "mode": llm.mode,
            "store": type(store).__name__,
            "postings": len(registry),
            "chunks": store.count,
        }

    @app.post("/api/postings", status_code=201)
    def add_posting(body: PostingIn):
        return registry.add(title=body.title, text=body.text, company=body.company)

    @app.get("/api/postings")
    def list_postings():
        return registry.list()

    @app.delete("/api/postings/{posting_id}", status_code=204)
    def delete_posting(posting_id: str):
        if not registry.delete(posting_id):
            raise HTTPException(status_code=404, detail="posting not found")

    @app.post("/api/chat")
    def chat(body: ChatIn):
        return rag.ask(body.question)

    return app


app = create_app()
